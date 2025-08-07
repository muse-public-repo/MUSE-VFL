#include "model.cpp"
#include "dataLoader.cpp"
#include <iostream>   
#include <cmath>
#include <vector>

void evaluate_model(BottomModel &guest, BottomModel &host, TopModel &top,
                    const string &p0_test_path, const string &p1_test_path) {
    CSVDataLoader test_loader;
    if (!test_loader.load(p0_test_path, p1_test_path)) {
        cerr << "Test data loading failed!" << endl;
        return;
    }

    float total_loss = 0.0f;
    int correct = 0;

    for (size_t i = 0; i < test_loader.size(); ++i) {
        vector<vector<int>> gx{test_loader.guest_x[i]};
        vector<vector<int>> hx{test_loader.host_x[i]};
        vector<float> label{test_loader.labels[i]};

        auto guest_out = guest.forward(gx);
        auto host_out  = host.forward(hx);
        auto [dot, pred] = top.forward(guest_out, host_out);

        float loss = -label[0] * log(pred[0] + 1e-6f) - (1 - label[0]) * log(1 - pred[0] + 1e-6f);
        total_loss += loss;

        int prediction = pred[0] >= 0.5 ? 1 : 0;
        if (prediction == static_cast<int>(label[0])) {
            correct++;
        }
    }

    float avg_loss = total_loss / test_loader.size();
    float accuracy = static_cast<float>(correct) / test_loader.size();
    cout << "[Test] Loss = " << avg_loss
         << ", Accuracy = " << accuracy * 100.0f << "%" << endl;
}

int main() {
    CSVDataLoader loader;
    if (!loader.load("train_p0.csv", "train_p1.csv")) {
        cerr << "read files failed" << endl;
        return 1;
    }
    BottomModel guest(8), host(14);
    TopModel top;
    size_t batch_size = 32;
    float lr = 0.01f;

    int epochs = 30;
    for (int epoch = 0; epoch < epochs; ++epoch) {
        float total_loss = 0.0f;
        int correct = 0;

        for (size_t i = 0; i < loader.size(); i += batch_size) {
            // size_t current_batch_size = std::min(batch_size, loader.size() - i);
            size_t current_batch_size = std::min(batch_size, loader.size() - i);
            vector<vector<int>> gx_batch;
            vector<vector<int>> hx_batch;
            vector<float> label_batch;
            vector<float> pred_batch;
            vector<float> loss_batch;
            vector<vector<float>> grad_guest(current_batch_size);
            vector<vector<float>> grad_host(current_batch_size);

            float batch_loss = 0.0f;
            int batch_correct = 0;

            for (size_t j = 0; j < current_batch_size; ++j) {
                size_t idx = i + j;
                gx_batch.push_back(loader.guest_x[idx]);
                hx_batch.push_back(loader.host_x[idx]);
                label_batch.push_back(loader.labels[idx]);
            }

            auto guest_out = guest.forward(gx_batch);
            auto host_out  = host.forward(hx_batch);
            auto [dot, pred] = top.forward(guest_out, host_out);
            pred_batch = pred;

            vector<float> grad_out(current_batch_size);
            for (size_t j = 0; j < current_batch_size; ++j) {
                float loss = -label_batch[j] * log(pred_batch[j] + 1e-6f)
                        - (1 - label_batch[j]) * log(1 - pred_batch[j] + 1e-6f);
                batch_loss += loss;

                int prediction = pred_batch[j] >= 0.5 ? 1 : 0;
                if (prediction == static_cast<int>(label_batch[j]))
                    correct++;

                grad_out[j] = pred_batch[j] - label_batch[j];
            }

            total_loss += batch_loss;

            auto [grad_g, grad_h] = top.backward(grad_out);
            auto start = std::chrono::high_resolution_clock::now();
            guest.backward(gx_batch, grad_g);
            host.backward(hx_batch, grad_h);
            auto end = std::chrono::high_resolution_clock::now();
            auto duration = std::chrono::duration_cast<std::chrono::microseconds>(end - start);
            std::cout << "time cost: " << duration.count() << " us" << std::endl;


            float effective_lr = lr / current_batch_size;
            guest.apply_gradients(effective_lr);
            host.apply_gradients(effective_lr);
            
            if ((i + current_batch_size) % 500 == 0) {
                float partial_acc = static_cast<float>(correct) / (i + current_batch_size);
                float partial_loss = total_loss / (i + current_batch_size);
                cout << "Sample " << i + current_batch_size
                    << ", AvgLoss = " << partial_loss
                    << ", Acc = " << partial_acc * 100.0f << "%" << endl;
            }
        }
        float avg_loss = total_loss / loader.size();
        float accuracy = static_cast<float>(correct) / loader.size();
        cout << "[Epoch " << epoch << "] Loss = " << avg_loss
            << ", Accuracy = " << accuracy * 100.0f << "%" << endl;
        evaluate_model(guest, host, top, "test_p0.csv", "test_p1.csv");
    }
    return 0;
}


