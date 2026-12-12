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

struct ConvLayer {
    int inChannels;
    int outChannels;
    std::vector<double> alpha;
    std::vector<double> beta;
    std::vector<double> kernels;
    std::vector<double> biases;
};

struct Model {
    int version, inputs, height, width, numConvs, steps;
    std::vector<ConvLayer> convs;
    std::vector<double> weights, outputBias;

    int area() const { return height * width; }
    int outStride() const { return 1 << numConvs; }
    int outHeight() const { return height / outStride(); }
    int outWidth() const { return width / outStride(); }
    int outArea() const { return outHeight() * outWidth(); }
};

struct Sample {
    int index, label, hardPrediction;
    Scores reference;
    std::vector<double> pixels;
};

struct PrecomputedConv {
    std::vector<bool> tapActive;            // [inChannels * 9]
    std::vector<Plaintext> masks;           // [outChannels * inChannels * 9], nullptr if zero
};

struct PrecomputedModel {
    std::vector<PrecomputedConv> convs;
    std::vector<Plaintext> readoutMasks;    // [10 * lastChannels], nullptr if all-zero
    size_t skippedConvTaps = 0;
    size_t totalConvTaps = 0;
    size_t convRotations = 0;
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
    if (!(stream >> model.version >> model.inputs >> model.height >> model.width >> model.numConvs >> model.steps)
        || model.version != 2 || model.inputs < 1 || model.numConvs < 1 || model.steps < 1) {
        throw std::runtime_error("Invalid v2 model header: " + path);
    }
    int stride = model.outStride();
    if (model.height % stride != 0 || model.width % stride != 0) {
        throw std::runtime_error("Image dimensions must be divisible by 2^numConvs");
    }
    int inCh = model.inputs;
    for (int l = 0; l < model.numConvs; ++l) {
        ConvLayer layer{};
        layer.inChannels = inCh;
        if (!(stream >> layer.outChannels) || layer.outChannels < 1) {
            throw std::runtime_error("Invalid conv layer header");
        }
        layer.alpha = readVector(stream, layer.outChannels);
        layer.beta = readVector(stream, layer.outChannels);
        layer.kernels = readVector(stream, layer.outChannels * layer.inChannels * 9);
        layer.biases = readVector(stream, layer.outChannels);
        inCh = layer.outChannels;
        model.convs.push_back(std::move(layer));
    }
    model.weights = readVector(stream, 10 * inCh * model.outArea());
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
    for (int l = 0; l < model.numConvs; ++l) {
        int inStride = 1 << l;
        for (int row = -1; row <= 1; ++row) {
            for (int col = -1; col <= 1; ++col) {
                if (row || col) {
                    offsets.insert((row * inStride * model.width + col * inStride) * lanes);
                }
            }
        }
    }
    int outStride = model.outStride();
    for (int shift = outStride; shift < paddedArea(model.area()); shift *= 2) {
        offsets.insert(shift * lanes);
    }
    return {offsets.begin(), offsets.end()};
}

double milliseconds(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

PrecomputedModel precomputePlaintexts(const Context& context, const Model& model, int lanes, int slots) {
    PrecomputedModel pre;
    pre.convs.resize(model.numConvs);
    constexpr double kZeroEps = 1e-12;

    for (int l = 0; l < model.numConvs; ++l) {
        const auto& layer = model.convs[l];
        int inStride = 1 << l;
        int outStride = 1 << (l + 1);
        uint32_t level = static_cast<uint32_t>(l * (1 + model.steps));
        int numTaps = layer.inChannels * 9;
        auto& pconv = pre.convs[l];
        pconv.tapActive.assign(numTaps, false);
        pconv.masks.resize(layer.outChannels * numTaps);
        pre.totalConvTaps += static_cast<size_t>(layer.outChannels) * numTaps;

        #pragma omp parallel for schedule(static)
        for (int filter = 0; filter < layer.outChannels; ++filter) {
            for (int tap = 0; tap < numTaps; ++tap) {
                double weight = layer.kernels[filter * numTaps + tap];
                if (std::abs(weight) < kZeroEps) {
                    continue;
                }
                int dy = ((tap % 9) / 3 - 1) * inStride;
                int dx = (tap % 3 - 1) * inStride;
                std::vector<double> mask(slots);
                for (int y = 0; y < model.height; y += outStride) {
                    for (int x = 0; x < model.width; x += outStride) {
                        if (y + dy >= 0 && y + dy < model.height && x + dx >= 0 && x + dx < model.width) {
                            auto start = mask.begin() + (y * model.width + x) * lanes;
                            std::fill_n(start, lanes, weight);
                        }
                    }
                }
                pconv.masks[filter * numTaps + tap] = context->MakeCKKSPackedPlaintext(mask, 1, level);
            }
        }
        for (int filter = 0; filter < layer.outChannels; ++filter) {
            for (int tap = 0; tap < numTaps; ++tap) {
                if (pconv.masks[filter * numTaps + tap]) {
                    pconv.tapActive[tap] = true;
                } else {
                    ++pre.skippedConvTaps;
                }
            }
        }
        for (int tap = 0; tap < numTaps; ++tap) {
            if (pconv.tapActive[tap] && tap % 9 != 4) {
                ++pre.convRotations;
            }
        }
    }

    int lastChannels = model.convs.back().outChannels;
    int outStride = model.outStride();
    uint32_t readoutLevel = static_cast<uint32_t>(model.numConvs * (1 + model.steps));
    pre.readoutMasks.resize(10 * lastChannels);

    #pragma omp parallel for collapse(2) schedule(static)
    for (int category = 0; category < 10; ++category) {
        for (int filter = 0; filter < lastChannels; ++filter) {
            int base = (category * lastChannels + filter) * model.outArea();
            bool nonZero = false;
            std::vector<double> mask(slots);
            for (int y = 0; y < model.height; y += outStride) {
                for (int x = 0; x < model.width; x += outStride) {
                    int feature = (y / outStride) * model.outWidth() + (x / outStride);
                    double weight = model.weights[base + feature];
                    if (std::abs(weight) >= kZeroEps) {
                        nonZero = true;
                        auto start = mask.begin() + (y * model.width + x) * lanes;
                        std::fill_n(start, lanes, weight);
                    }
                }
            }
            if (nonZero) {
                pre.readoutMasks[category * lastChannels + filter] =
                    context->MakeCKKSPackedPlaintext(mask, 1, readoutLevel);
            }
        }
    }
    return pre;
}

std::vector<Cipher> encryptImages(const Context& context, const PublicKey<DCRTPoly>& key,
                                  const Model& model, const std::vector<Sample>& samples,
                                  int begin, int count, int lanes, int slots) {
    std::vector<Cipher> images(model.inputs);
    #pragma omp parallel for schedule(static)
    for (int channel = 0; channel < model.inputs; ++channel) {
        std::vector<double> values(slots);
        for (int location = 0; location < model.area(); ++location) {
            for (int lane = 0; lane < count; ++lane) {
                values[location * lanes + lane] = samples[begin + lane].pixels[channel * model.area() + location];
            }
        }
        images[channel] = context->Encrypt(key, context->MakeCKKSPackedPlaintext(values));
    }
    return images;
}

std::vector<Cipher> rotateFeatures(const Context& context, const Model& model,
                                   const std::vector<Cipher>& features, const std::vector<bool>& tapActive,
                                   int inStride, int lanes) {
    const int nFeat = static_cast<int>(features.size());
    const uint32_t m = context->GetRingDimension() * 2;
    std::vector<std::shared_ptr<std::vector<DCRTPoly>>> precomps(nFeat);
    #pragma omp parallel for schedule(static)
    for (int c = 0; c < nFeat; ++c) {
        bool needRotate = false;
        for (int k = 0; k < 9; ++k) {
            if (k != 4 && tapActive[c * 9 + k]) {
                needRotate = true;
                break;
            }
        }
        if (needRotate) {
            precomps[c] = context->EvalFastRotationPrecompute(features[c]);
        }
    }

    std::vector<Cipher> rotations(nFeat * 9);
    #pragma omp parallel for schedule(static)
    for (int tap = 0; tap < nFeat * 9; ++tap) {
        if (!tapActive[tap]) {
            continue;
        }
        int c = tap / 9;
        int k = tap % 9;
        int row = k / 3 - 1;
        int col = k % 3 - 1;
        int shift = (row * inStride * model.width + col * inStride) * lanes;
        if (shift == 0) {
            rotations[tap] = features[c];
        } else {
            rotations[tap] = context->EvalFastRotation(features[c], static_cast<uint32_t>(shift), m, precomps[c]);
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

Cipher convolution(const Context& context, const ConvLayer& layer, const PrecomputedConv& pconv,
                   const std::vector<Cipher>& rotations, int filter) {
    Cipher current;
    int numTaps = layer.inChannels * 9;
    int base = filter * numTaps;
    for (int tap = 0; tap < numTaps; ++tap) {
        const auto& encoded = pconv.masks[base + tap];
        if (!encoded) {
            continue;
        }
        accumulate(context, current, context->EvalMult(rotations[tap], encoded));
    }
    return context->EvalAdd(current, layer.biases[filter]);
}

Cipher timeSum(const Context& context, int steps, double alpha, double beta, const Cipher& current) {
    Cipher activity;
    Cipher voltage = current;
    for (int step = 0; step < steps; ++step) {
        auto shifted = context->EvalAdd(voltage, alpha);
        auto spike = context->EvalAdd(context->EvalSquare(shifted), beta);
        accumulate(context, activity, spike);
        if (step + 1 < steps) {
            voltage = context->EvalAdd(context->EvalSub(voltage, spike), current);
        }
    }
    return activity;
}

std::array<Cipher, 10> evaluate(const Context& context, const Model& model, const PrecomputedModel& pre,
                                const std::vector<Cipher>& images, int lanes) {
    std::vector<Cipher> features = images;
    for (int l = 0; l < model.numConvs; ++l) {
        const auto& layer = model.convs[l];
        const auto& pconv = pre.convs[l];
        int inStride = 1 << l;
        const auto rotations = rotateFeatures(context, model, features, pconv.tapActive, inStride, lanes);
        std::vector<Cipher> nextFeatures(layer.outChannels);
        #pragma omp parallel for schedule(static)
        for (int filter = 0; filter < layer.outChannels; ++filter) {
            auto current = convolution(context, layer, pconv, rotations, filter);
            nextFeatures[filter] = timeSum(context, model.steps, layer.alpha[filter], layer.beta[filter], current);
        }
        features = std::move(nextFeatures);
    }

    int lastChannels = static_cast<int>(features.size());
    int outStride = model.outStride();
    std::array<Cipher, 10> outputs;

    #pragma omp parallel for schedule(static)
    for (int category = 0; category < 10; ++category) {
        Cipher scores;
        for (int filter = 0; filter < lastChannels; ++filter) {
            const auto& encoded = pre.readoutMasks[category * lastChannels + filter];
            if (!encoded) {
                continue;
            }
            accumulate(context, scores, context->EvalMult(features[filter], encoded));
        }
        for (int shift = outStride; shift < paddedArea(model.area()); shift *= 2) {
            scores = context->EvalAdd(scores, context->EvalRotate(scores, shift * lanes));
        }
        outputs[category] = context->EvalAdd(scores, model.outputBias[category]);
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
        if (argc != 7 && argc != 9) {
            throw std::runtime_error(
                "Usage: snn_ckks MODEL SAMPLES OUTPUT_DIR LANES LIMIT DEPTH [FIRST_MOD_BITS SCALING_MOD_BITS]");
        }
        omp_set_max_active_levels(1);
        const auto model = loadModel(argv[1]);
        int lanes = std::stoi(argv[4]);
        int limit = std::stoi(argv[5]);
        int depth = std::stoi(argv[6]);
        int firstModBits = (argc == 9) ? std::stoi(argv[7]) : 40;
        int scalingModBits = (argc == 9) ? std::stoi(argv[8]) : 32;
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
        settings.SetFirstModSize(firstModBits);
        settings.SetScalingModSize(scalingModBits);
        settings.SetBatchSize(slots);
        settings.SetSecurityLevel(HEStd_128_classic);
        if (slots <= 4096 && depth <= 5) {
            settings.SetKeySwitchTechnique(BV);
            settings.SetDigitSize(10);
        }
        auto context = GenCryptoContext(settings);
        context->Enable(PKE);
        context->Enable(KEYSWITCH);
        context->Enable(LEVELEDSHE);
        context->Enable(ADVANCEDSHE);
        std::cout << "ring=" << context->GetRingDimension() << " slots=" << slots << " depth=" << depth
                  << " mods=" << firstModBits << "/" << scalingModBits << std::endl;
        auto start = Clock::now();
        auto key = context->KeyGen();
        context->EvalMultKeyGen(key.secretKey);
        context->EvalRotateKeyGen(key.secretKey, rotationOffsets(model, lanes));
        double keyMilliseconds = milliseconds(start);

        start = Clock::now();
        const auto precomputed = precomputePlaintexts(context, model, lanes, slots);
        double precomputeMilliseconds = milliseconds(start);
        std::cout << "precompute_ms=" << precomputeMilliseconds << " skipped_taps=" << precomputed.skippedConvTaps
                  << "/" << precomputed.totalConvTaps << std::endl;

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
            auto predictions = evaluate(context, model, precomputed, images, lanes);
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
                   << ",\n  \"first_mod_bits\": " << firstModBits
                   << ",\n  \"scaling_mod_bits\": " << scalingModBits
                   << ",\n  \"key_generation_ms\": " << keyMilliseconds
                   << ",\n  \"precompute_ms\": " << precomputeMilliseconds
                   << ",\n  \"conv_multiplications_per_batch\": "
                   << precomputed.totalConvTaps - precomputed.skippedConvTaps
                   << ",\n  \"conv_rotations_per_batch\": " << precomputed.convRotations
                   << ",\n  \"peak_rss_kib\": " << usage.ru_maxrss << "\n}\n";
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
