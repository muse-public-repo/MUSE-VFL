#include "model.cpp"
#include "dataLoader.cpp"
#include <iostream>   
#include <chrono>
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
    float lr = 0.01f;
    int epochs = 30;
    for (int epoch = 0; epoch < epochs; ++epoch) {
        float total_loss = 0.0f;
        int correct = 0;

        for (size_t i = 0; i < loader.size(); ++i) {
            vector<vector<int>> gx{loader.guest_x[i]};
            vector<vector<int>> hx{loader.host_x[i]};
            vector<float> label{loader.labels[i]};

            auto guest_out = guest.forward(gx);
            auto host_out  = host.forward(hx);
            auto [dot, pred] = top.forward(guest_out, host_out);

            float loss = -label[0] * log(pred[0] + 1e-6f) - (1 - label[0]) * log(1 - pred[0] + 1e-6f);
            total_loss += loss;

            int prediction = pred[0] >= 0.5 ? 1 : 0;
            if (prediction == static_cast<int>(label[0])) {
                correct += 1;
            }

            vector<float> grad_out = {pred[0] - label[0]};
            auto [grad_guest, grad_host] = top.backward(grad_out);
            auto start = std::chrono::high_resolution_clock::now();
            guest.backward(gx, grad_guest);
            host.backward(hx, grad_host);
            auto end = std::chrono::high_resolution_clock::now();
            auto duration = std::chrono::duration_cast<std::chrono::microseconds>(end - start);
            std::cout << "time cost: " << duration.count() << " us" << std::endl;

            guest.apply_gradients(lr);
            host.apply_gradients(lr);

            if ((i + 1) % 1000 == 0) {
                float partial_acc = static_cast<float>(correct) / (i + 1);
                float partial_loss = total_loss / (i + 1);
                cout << "  [Progress] Sample " << i + 1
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


