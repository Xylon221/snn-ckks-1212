#include "openfhe.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <omp.h>
#include <set>
#include <stdexcept>
#include <string>
#include <sys/resource.h>
#include <vector>

using namespace lbcrypto;

using Context = CryptoContext<DCRTPoly>;
using Cipher = Ciphertext<DCRTPoly>;
using Clock = std::chrono::steady_clock;
using Scores = std::array<double, 10>;

struct Model {
    int inputs, height, width, filters, steps;
    double leak;
    std::vector<double> polynomial, kernels, biases, weights, outputBias;

    int area() const { return height * width; }
    int pooledArea() const { return (height / 4) * (width / 4); }
};

struct Sample {
    int index, label, hardPrediction;
    Scores reference;
    std::vector<double> pixels;
};

std::vector<double> readVector(std::istream& stream, int count) {
    std::vector<double> values(count);
    for (auto& value : values) {
        if (!(stream >> value)) {
            throw std::runtime_error("Invalid numeric input");
        }
    }
    return values;
}

Model loadModel(const std::string& path) {
    std::ifstream stream(path);
    Model model{};
    if (!(stream >> model.inputs >> model.height >> model.width >> model.filters >> model.steps >> model.leak)
        || model.inputs < 1 || model.height < 4 || model.width < 4 || model.height % 4
        || model.width % 4 || model.filters < 1 || model.steps < 1) {
        throw std::runtime_error("Invalid model header: " + path);
    }
    model.polynomial = readVector(stream, 4);
    model.kernels = readVector(stream, model.filters * model.inputs * 9);
    model.biases = readVector(stream, model.filters);
    model.weights = readVector(stream, 10 * model.filters * model.pooledArea());
    model.outputBias = readVector(stream, 10);
    return model;
}

std::vector<Sample> loadSamples(const std::string& path, const Model& model, int limit) {
    std::ifstream stream(path);
    int count;
    if (!(stream >> count) || count < 1) {
        throw std::runtime_error("Invalid samples header: " + path);
    }
    std::vector<Sample> samples(std::min(count, limit));
    for (auto& sample : samples) {
        if (!(stream >> sample.index >> sample.label >> sample.hardPrediction)) {
            throw std::runtime_error("Invalid sample header");
        }
        auto scores = readVector(stream, 10);
        std::copy(scores.begin(), scores.end(), sample.reference.begin());
        sample.pixels = readVector(stream, model.inputs * model.area());
    }
    return samples;
}

int paddedArea(int area) {
    int size = 1;
    while (size < area) {
        size *= 2;
    }
    return size;
}

std::vector<int32_t> rotationOffsets(const Model& model, int lanes) {
    std::set<int32_t> offsets;
    for (int row = -1; row <= 1; ++row) {
        for (int col = -1; col <= 1; ++col) {
            if (row || col) {
                offsets.insert((row * model.width + col) * lanes);
            }
        }
    }
    for (int shift = 1; shift < paddedArea(model.area()); shift *= 2) {
        offsets.insert(shift * lanes);
    }
    return {offsets.begin(), offsets.end()};
}

double milliseconds(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

std::vector<Cipher> encryptImages(const Context& context, const PublicKey<DCRTPoly>& key,
                                  const Model& model, const std::vector<Sample>& samples,
                                  int begin, int count, int lanes, int slots) {
    std::vector<Cipher> images;
    for (int channel = 0; channel < model.inputs; ++channel) {
        std::vector<double> values(slots);
        for (int location = 0; location < model.area(); ++location) {
            for (int lane = 0; lane < count; ++lane) {
                values[location * lanes + lane] = samples[begin + lane].pixels[channel * model.area() + location];
            }
        }
        images.push_back(context->Encrypt(key, context->MakeCKKSPackedPlaintext(values)));
    }
    return images;
}

std::vector<Cipher> rotateImages(const Context& context, const Model& model,
                                 const std::vector<Cipher>& images, int lanes) {
    std::vector<Cipher> rotations;
    for (const auto& image : images) {
        for (int row = -1; row <= 1; ++row) {
            for (int col = -1; col <= 1; ++col) {
                int shift = (row * model.width + col) * lanes;
                rotations.push_back(shift ? context->EvalRotate(image, shift) : image);
            }
        }
    }
    return rotations;
}

void accumulate(const Context& context, Cipher& sum, const Cipher& term) {
    if (sum) {
        context->EvalAddInPlace(sum, term);
    } else {
        sum = term;
    }
}

Cipher convolution(const Context& context, const Model& model, const std::vector<Cipher>& rotations,
                   int filter, int lanes, int slots) {
    Cipher current;
    for (int tap = 0; tap < static_cast<int>(rotations.size()); ++tap) {
        int dy = (tap % 9) / 3 - 1;
        int dx = tap % 3 - 1;
        double weight = model.kernels[filter * model.inputs * 9 + tap];
        std::vector<double> mask(slots);
        for (int y = 0; y < model.height; y += 2) {
            for (int x = 0; x < model.width; x += 2) {
                if (y + dy >= 0 && y + dy < model.height && x + dx >= 0 && x + dx < model.width) {
                    auto start = mask.begin() + (y * model.width + x) * lanes;
                    std::fill_n(start, lanes, weight);
                }
            }
        }
        auto encoded = context->MakeCKKSPackedPlaintext(mask);
        accumulate(context, current, context->EvalMult(rotations[tap], encoded));
    }
    return context->EvalAdd(current, model.biases[filter]);
}

Cipher timeSum(const Context& context, const Model& model, const Cipher& current) {
    Cipher activity;
    Cipher voltage = current;
    for (int step = 0; step < model.steps; ++step) {
        auto spike = context->EvalPoly(voltage, model.polynomial);
        accumulate(context, activity, spike);
        if (step + 1 < model.steps) {
            auto residual = context->EvalSub(voltage, spike);
            voltage = context->EvalAdd(current, context->EvalMult(residual, model.leak));
        }
    }
    return activity;
}

std::vector<double> readoutMask(const Model& model, int category, int filter, int lanes, int slots) {
    std::vector<double> mask(slots);
    int base = (category * model.filters + filter) * model.pooledArea();
    for (int y = 0; y < model.height; y += 2) {
        for (int x = 0; x < model.width; x += 2) {
            int feature = (y / 4) * (model.width / 4) + x / 4;
            double weight = model.weights[base + feature] / (4 * model.steps);
            auto start = mask.begin() + (y * model.width + x) * lanes;
            std::fill_n(start, lanes, weight);
        }
    }
    return mask;
}

std::array<Cipher, 10> evaluate(const Context& context, const Model& model,
                               const std::vector<Cipher>& images, int lanes, int slots) {
    const auto rotations = rotateImages(context, model, images, lanes);
    std::array<Cipher, 10> outputs;
    for (int filter = 0; filter < model.filters; ++filter) {
        auto current = convolution(context, model, rotations, filter, lanes, slots);
        auto activity = timeSum(context, model, current);
        for (int category = 0; category < 10; ++category) {
            auto mask = readoutMask(model, category, filter, lanes, slots);
            auto encoded = context->MakeCKKSPackedPlaintext(mask, 1, activity->GetLevel());
            accumulate(context, outputs[category], context->EvalMult(activity, encoded));
        }
    }
    for (int category = 0; category < 10; ++category) {
        auto& scores = outputs[category];
        for (int shift = 1; shift < paddedArea(model.area()); shift *= 2) {
            scores = context->EvalAdd(scores, context->EvalRotate(scores, shift * lanes));
        }
        scores = context->EvalAdd(scores, model.outputBias[category]);
    }
    return outputs;
}

int argmax(const Scores& scores) {
    return std::max_element(scores.begin(), scores.end()) - scores.begin();
}

void writeSample(std::ostream& csv, const Sample& sample, const Scores& scores, int batch) {
    double error = 0;
    double maximum = 0;
    for (int category = 0; category < 10; ++category) {
        if (!std::isfinite(scores[category])) {
            throw std::runtime_error("Decryption produced a non-finite score");
        }
        double difference = std::abs(sample.reference[category] - scores[category]);
        error += difference;
        maximum = std::max(maximum, difference);
    }
    csv << sample.index << ',' << sample.label << ',' << sample.hardPrediction << ','
        << argmax(sample.reference) << ',' << argmax(scores) << ',' << error / 10 << ','
        << maximum << ',' << batch;
    for (double score : scores) {
        csv << ',' << score;
    }
    csv << '\n';
}

int main(int argc, char** argv) {
    try {
        if (argc != 7) {
            throw std::runtime_error("Usage: snn_ckks MODEL SAMPLES OUTPUT_DIR LANES LIMIT DEPTH");
        }
        const auto model = loadModel(argv[1]);
        int lanes = std::stoi(argv[4]);
        int limit = std::stoi(argv[5]);
        int depth = std::stoi(argv[6]);
        if (lanes < 1 || (lanes & (lanes - 1)) || limit < 1 || depth < 1) {
            throw std::runtime_error("LANES must be a positive power of two; LIMIT and DEPTH must be positive");
        }
        const auto samples = loadSamples(argv[2], model, limit);
        std::string output = argv[3];
        std::ofstream csv(output + "/predictions.csv");
        std::ofstream timings(output + "/batches.csv");
        std::ofstream parameters(output + "/ckks.json");
        if (!csv || !timings || !parameters) {
            throw std::runtime_error("Cannot open output files in " + output);
        }
        int slots = paddedArea(model.area()) * lanes;
        CCParams<CryptoContextCKKSRNS> settings;
        settings.SetMultiplicativeDepth(depth);
        settings.SetFirstModSize(50);
        settings.SetScalingModSize(40);
        settings.SetBatchSize(slots);
        settings.SetSecurityLevel(HEStd_128_classic);
        auto context = GenCryptoContext(settings);
        context->Enable(PKE);
        context->Enable(KEYSWITCH);
        context->Enable(LEVELEDSHE);
        context->Enable(ADVANCEDSHE);
        std::cout << "ring=" << context->GetRingDimension() << " slots=" << slots << " depth=" << depth << std::endl;
        auto start = Clock::now();
        auto key = context->KeyGen();
        context->EvalMultKeyGen(key.secretKey);
        context->EvalRotateKeyGen(key.secretKey, rotationOffsets(model, lanes));
        double keyMilliseconds = milliseconds(start);
        csv << std::setprecision(12)
            << "index,label,hard_prediction,polynomial_prediction,ckks_prediction,mae,max_abs_error,batch";
        for (int category = 0; category < 10; ++category) {
            csv << ",ckks_" << category;
        }
        csv << '\n';
        timings << "batch,images,encrypt_ms,evaluate_ms,decrypt_ms,output_level\n";
        for (int begin = 0; begin < static_cast<int>(samples.size()); begin += lanes) {
            int count = std::min(lanes, static_cast<int>(samples.size()) - begin);
            start = Clock::now();
            auto images = encryptImages(context, key.publicKey, model, samples, begin, count, lanes, slots);
            double encryptMilliseconds = milliseconds(start);
            start = Clock::now();
            auto predictions = evaluate(context, model, images, lanes, slots);
            double inferenceMilliseconds = milliseconds(start);
            start = Clock::now();
            std::vector<Scores> scores(count);
            for (int category = 0; category < 10; ++category) {
                Plaintext decoded;
                if (!context->Decrypt(key.secretKey, predictions[category], &decoded).isValid) {
                    throw std::runtime_error("CKKS decryption failed");
                }
                decoded->SetLength(count);
                auto values = decoded->GetRealPackedValue();
                for (int lane = 0; lane < count; ++lane) {
                    scores[lane][category] = values[lane];
                }
            }
            double decryptMilliseconds = milliseconds(start);
            int batch = begin / lanes;
            for (int lane = 0; lane < count; ++lane) {
                writeSample(csv, samples[begin + lane], scores[lane], batch);
            }
            timings << batch << ',' << count << ',' << encryptMilliseconds << ',' << inferenceMilliseconds
                    << ',' << decryptMilliseconds << ',' << predictions.front()->GetLevel() << std::endl;
            csv.flush();
            std::cout << "batch=" << batch << " images=" << count << " evaluate_ms=" << inferenceMilliseconds
                      << " level=" << predictions.front()->GetLevel() << std::endl;
        }
        rusage usage{};
        getrusage(RUSAGE_SELF, &usage);
        parameters << "{\n  \"security\": \"HEStd_128_classic\",\n  \"ring_dimension\": "
                   << context->GetRingDimension() << ",\n  \"slots\": " << slots
                   << ",\n  \"lanes\": " << lanes << ",\n  \"depth\": " << depth
                   << ",\n  \"omp_threads\": " << omp_get_max_threads()
                   << ",\n  \"first_mod_bits\": 50,\n  \"scaling_mod_bits\": 40"
                   << ",\n  \"key_generation_ms\": " << keyMilliseconds
                   << ",\n  \"peak_rss_kib\": " << usage.ru_maxrss << "\n}\n";
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
