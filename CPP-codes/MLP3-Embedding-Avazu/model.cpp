#include <vector>
#include <cmath>
#include <cstdlib>
#include <iostream>

using namespace std;

class Embedding {
public:
    int vocab_size;
    int embed_dim;
    vector<vector<float>> weights; 
    vector<vector<float>> grad;

    Embedding(int vocab_size, int embed_dim) : vocab_size(vocab_size), embed_dim(embed_dim) {
        weights.resize(vocab_size, vector<float>(embed_dim));
        grad.resize(vocab_size, vector<float>(embed_dim, 0.0f));
        for (auto &vec : weights)
            for (auto &val : vec)
                val = ((float)rand() / RAND_MAX - 0.5f) * 0.1f;
    }

    vector<vector<float>> forward(const vector<vector<int>> &x) {
        vector<vector<float>> out;
        for (const auto &row : x) {
            vector<float> vec;
            for (int idx : row) {
                int hash_idx = idx % vocab_size;
                vec.insert(vec.end(), weights[hash_idx].begin(), weights[hash_idx].end());
            }
            out.push_back(vec);
        }
        return out;
    }


    void backward(const vector<vector<int>> &x, const vector<vector<float>> &grad_output) {
        for (size_t i = 0; i < x.size(); ++i) {
            for (size_t j = 0; j < x[i].size(); ++j) {
                int idx = x[i][j] % vocab_size;
                for (int k = 0; k < embed_dim; ++k) {
                    grad[idx][k] += grad_output[i][j * embed_dim + k];
                }
            }
        }
    }

    void apply_gradients(float lr) {
    for (int i = 0; i < vocab_size; ++i)
        for (int j = 0; j < embed_dim; ++j) {
            weights[i][j] -= lr * grad[i][j];
            grad[i][j] = 0.0f;
        }
    }

};

class Linear {
public:
    int in_dim, out_dim;
    vector<vector<float>> weights;  
    vector<float> bias;             
    vector<vector<float>> grad_w;
    vector<float> grad_b;

    Linear(int in_dim, int out_dim) : in_dim(in_dim), out_dim(out_dim) {
        weights.resize(out_dim, vector<float>(in_dim));
        bias.resize(out_dim, 0.0f);
        grad_w.resize(out_dim, vector<float>(in_dim, 0.0f));
        grad_b.resize(out_dim, 0.0f);
        for (auto &row : weights)
            for (auto &val : row)
                val = ((float)rand() / RAND_MAX - 0.5f) * 0.01f;
    }

    vector<vector<float>> forward(const vector<vector<float>> &x) {
        vector<vector<float>> out(x.size(), vector<float>(out_dim));
        for (size_t b = 0; b < x.size(); ++b)
            for (int o = 0; o < out_dim; ++o)
                for (int i = 0; i < in_dim; ++i)
                    out[b][o] += x[b][i] * weights[o][i];
        for (size_t b = 0; b < x.size(); ++b)
            for (int o = 0; o < out_dim; ++o)
                out[b][o] += bias[o];
        return out;
    }

    vector<vector<float>> backward(const vector<vector<float>> &x, const vector<vector<float>> &grad_output) {
        for (size_t b = 0; b < x.size(); ++b) {
            for (int o = 0; o < out_dim; ++o) {
                for (int i = 0; i < in_dim; ++i) {
                    grad_w[o][i] += grad_output[b][o] * x[b][i];
                }
                grad_b[o] += grad_output[b][o];
            }
        }

        vector<vector<float>> grad_input(x.size(), vector<float>(in_dim, 0.0f));
        for (size_t b = 0; b < x.size(); ++b)
            for (int i = 0; i < in_dim; ++i)
                for (int o = 0; o < out_dim; ++o)
                    grad_input[b][i] += grad_output[b][o] * weights[o][i];
        return grad_input;
    }
    void apply_gradients(float lr) {
    for (int o = 0; o < out_dim; ++o) {
        for (int i = 0; i < in_dim; ++i) {
            weights[o][i] -= lr * grad_w[o][i];
            grad_w[o][i] = 0.0f;
        }
        bias[o] -= lr * grad_b[o];
        grad_b[o] = 0.0f;
        }
    }

};

vector<vector<float>> relu(const vector<vector<float>> &x) {
    vector<vector<float>> out = x;
    for (auto &row : out)
        for (auto &val : row)
            val = max(0.0f, val);
    return out;
}

vector<vector<float>> relu_backward(const vector<vector<float>> &x, const vector<vector<float>> &grad_output) {
    vector<vector<float>> grad = grad_output;
    for (size_t i = 0; i < x.size(); ++i)
        for (size_t j = 0; j < x[0].size(); ++j)
            grad[i][j] *= x[i][j] > 0 ? 1.0f : 0.0f;
    return grad;
}

vector<float> dot_product(const vector<vector<float>> &a, const vector<vector<float>> &b) {
    vector<float> out(a.size());
    for (size_t i = 0; i < a.size(); ++i)
        for (size_t j = 0; j < a[0].size(); ++j)
            out[i] += a[i][j] * b[i][j];
    return out;
}

vector<float> sigmoid(const vector<float> &x) {
    vector<float> out(x.size());
    for (size_t i = 0; i < x.size(); ++i)
        out[i] = 1.0f / (1.0f + exp(-x[i]));
    return out;
}

vector<float> sigmoid_backward(const vector<float> &sigmoid_out, const vector<float> &grad_output) {
    vector<float> grad(sigmoid_out.size());
    for (size_t i = 0; i < sigmoid_out.size(); ++i)
        grad[i] = grad_output[i] * sigmoid_out[i] * (1.0f - sigmoid_out[i]);
    return grad;
}

class BottomModel {
public:
    int input_dim;
    Embedding embedding;
    Linear fc1;
    Linear fc2;
    vector<vector<float>> x_embed;  
    vector<vector<float>> x_fc1;

    BottomModel(int input_dim, int num_buckets = 1000000, int embedding_dim = 128)
        : input_dim(input_dim),
          embedding(num_buckets, embedding_dim),
          fc1(input_dim * embedding_dim, 256),
          fc2(256, 256) {}

    vector<vector<float>> forward(const vector<vector<int>> &x) {
        x_embed = embedding.forward(x); // [batch, input_dim * embed_dim]
        x_fc1 = fc1.forward(x_embed);
        vector<vector<float>> x_relu = relu(x_fc1);
        return fc2.forward(x_relu);
    }

    vector<vector<float>> backward(const vector<vector<int>> &x, const vector<vector<float>> &grad_out) {

        vector<vector<float>> grad_fc1_out = fc2.backward(relu(x_fc1), grad_out);


        vector<vector<float>> grad_relu = relu_backward(x_fc1, grad_fc1_out);


        vector<vector<float>> grad_embed = fc1.backward(x_embed, grad_relu);


        embedding.backward(x, grad_embed);

        return grad_embed;  
    }
    void apply_gradients(float lr) {
        embedding.apply_gradients(lr);
        fc1.apply_gradients(lr);
        fc2.apply_gradients(lr);
    }

};

class TopModel {
public:
    vector<vector<float>> guest_cache;
    vector<vector<float>> host_cache;
    vector<float> sigmoid_out;

    pair<vector<float>, vector<float>> forward(const vector<vector<float>> &guest_act,
                                               const vector<vector<float>> &host_act) {
        guest_cache = guest_act;
        host_cache = host_act;

        vector<float> dot = dot_product(guest_act, host_act);
        sigmoid_out = sigmoid(dot);
        return {dot, sigmoid_out};
    }


    pair<vector<vector<float>>, vector<vector<float>>> backward(const vector<float> &grad_out) {
        vector<float> grad_sigmoid = sigmoid_backward(sigmoid_out, grad_out); // [batch]
        vector<vector<float>> grad_guest(guest_cache.size(), vector<float>(guest_cache[0].size(), 0.0f));
        vector<vector<float>> grad_host(host_cache.size(), vector<float>(host_cache[0].size(), 0.0f));

        for (size_t i = 0; i < grad_sigmoid.size(); ++i)
            for (size_t j = 0; j < grad_guest[0].size(); ++j) {
                grad_guest[i][j] = grad_sigmoid[i] * host_cache[i][j];
                grad_host[i][j] = grad_sigmoid[i] * guest_cache[i][j];
            }
        return {grad_guest, grad_host};
    }
};

