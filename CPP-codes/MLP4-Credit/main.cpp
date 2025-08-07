#include "models.h"
#include "batch_data_loader.h"
#include <iostream>

int main() {

    DataLoader loader_alice("train.csv", 0, 11, 23, true, 4);
    DataLoader loader_bob("train.csv", 12, 22, 23, true, 4);

    DataLoader loader_alice_val("val.csv", 0, 11, 23, true, 4);
    DataLoader loader_bob_val("val.csv", 12, 22, 23, true, 4);

    DataLoader loader_alice_test("test.csv", 0, 11, 23, true, 4);
    DataLoader loader_bob_test("test.csv", 12, 22, 23, true, 4);

    LocalModel_MLP4 model_alice(12, 2);  
    LocalModel_MLP4 model_bob(11, 2);
    GlobalModel_MLP4 global_model(4, 1); 

    double learning_rate = 0.0005;
    int epoches=100;


    for (int epoch = 0; epoch < epoches; ++epoch) {
        loader_alice.reset();
        loader_bob.reset();

        double epoch_loss = 0.0;
        int batch_count = 0;

        double total_acc = 0.0, total_tpr = 0.0, total_fpr = 0.0;

        while (loader_alice.has_next() && loader_bob.has_next()) {
            auto [x_alice, y_batch] = loader_alice.next_batch();
            auto [x_bob, _] = loader_bob.next_batch();


            MatrixXd out_alice = model_alice.forward(x_alice);
            MatrixXd out_bob   = model_bob.forward(x_bob);


            MatrixXd global_out = global_model.forward(out_alice, out_bob);


            double loss = compute_logistic_loss(global_out, y_batch);
            epoch_loss += loss;


            MatrixXd grad_logits = compute_logistic_gradient(global_out, y_batch);


            MatrixXd grad_local = global_model.backward(grad_logits, learning_rate);
            MatrixXd grad_alice = grad_local.leftCols(out_alice.cols());
            MatrixXd grad_bob   = grad_local.rightCols(out_bob.cols());
            auto start = std::chrono::high_resolution_clock::now();
            model_alice.backward(grad_alice, learning_rate);
            model_bob.backward(grad_bob, learning_rate);
            auto end = std::chrono::high_resolution_clock::now();
            auto duration = std::chrono::duration_cast<std::chrono::microseconds>(end - start);
            std::cout << "time cost: " << duration.count() << " us" << std::endl;

            ++batch_count;
            Metrics metrics = evaluate_metrics(global_out, y_batch);
            total_acc += metrics.acc;
            total_tpr += metrics.tpr;
            total_fpr += metrics.fpr;
        }

        std::cout << "Epoch training " << epoch + 1
          << ", Loss: " << (epoch_loss / batch_count)
          << ", ACC: " << (total_acc / batch_count)
          << ", TPR: " << (total_tpr / batch_count)
          << ", FPR: " << (total_fpr / batch_count)
          << std::endl;

        loader_alice_val.reset();
        loader_bob_val.reset();
        double val_loss = 0.0;
        int val_count = 0;
        double val_acc = 0.0, val_tpr = 0.0, val_fpr = 0.0;

        while (loader_alice_val.has_next() && loader_bob_val.has_next()) {
            auto [x_alice, y_val] = loader_alice_val.next_batch();
            auto [x_bob, _] = loader_bob_val.next_batch();

            MatrixXd out_alice = model_alice.forward(x_alice);
            MatrixXd out_bob = model_bob.forward(x_bob);
            MatrixXd global_out = global_model.forward(out_alice, out_bob);

            double loss = compute_logistic_loss(global_out, y_val);
            val_loss += loss;

            Metrics metrics = evaluate_metrics(global_out, y_val);
            val_acc += metrics.acc;
            val_tpr += metrics.tpr;
            val_fpr += metrics.fpr;

            ++val_count;
        }

        std::cout << "[Validation] "
                  << "Loss: " << (val_loss / val_count)
                  << ", ACC: " << (val_acc / val_count)
                  << ", TPR: " << (val_tpr / val_count)
                  << ", FPR: " << (val_fpr / val_count)
                  << std::endl;

    }
    loader_alice_test.reset();
    loader_bob_test.reset();
    double test_loss = 0.0;
    int test_count = 0;
    double test_acc = 0.0, test_tpr = 0.0, test_fpr = 0.0;

    while (loader_alice_test.has_next() && loader_bob_test.has_next()) {
        auto [x_alice, y_test] = loader_alice_test.next_batch();
        auto [x_bob, _] = loader_bob_test.next_batch();

        MatrixXd out_alice = model_alice.forward(x_alice);
        MatrixXd out_bob = model_bob.forward(x_bob);
        MatrixXd global_out = global_model.forward(out_alice, out_bob);

        double loss = compute_logistic_loss(global_out, y_test);
        test_loss += loss;

        Metrics metrics = evaluate_metrics(global_out, y_test);
        test_acc += metrics.acc;
        test_tpr += metrics.tpr;
        test_fpr += metrics.fpr;

        ++test_count;
    }

    std::cout << "[Test Result] "
              << "Loss: " << (test_loss / test_count)
              << ", ACC: " << (test_acc / test_count)
              << ", TPR: " << (test_tpr / test_count)
              << ", FPR: " << (test_fpr / test_count)
              << std::endl;
    return 0;
}
