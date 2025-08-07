#include <openssl/bn.h>
#include <openssl/bio.h>
#include <openssl/err.h>
#include "emp-tool/emp-tool.h"
#include "emp-sh2pc/emp-sh2pc.h"
#include "emp-ot/emp-ot.h"  
#include <iostream>
#include "MLP3.hpp"
#include "data_load.hpp"
#include <chrono>

using namespace emp;
using namespace std;
using namespace std::chrono;

int main(int argc, char** argv) {
    if (argc < 2) {
        cerr << "Usage: " << argv[0] << " <party: 1 for Alice>" << endl;
        return 1;
    }
    int party = atoi(argv[1]);
    NetIO * io = new NetIO("127.0.0.1", 12345);
    setup_semi_honest(io, party);
    double learning_rate = 0.001;
    int epoches=20;
    int batch_size=32;

    HEParams params = init_default_he_params();
    auto x_left = read_csv_matrix("x_left_train.csv");
    // auto x_right = read_csv_matrix("x_right_train.csv");
    auto y = read_csv_labels("y_train.csv");

    LocalCNN localA(28, 14), localB(28, 14);
    GlobalCNN_EMP global_model(256,256);
    double total_loss = 0.0;
    int correct = 0;
    int total = 0;
    for (int epoch = 0; epoch < 100; ++epoch) {
        std::cout << "Epoch " << epoch << std::endl;
        for (size_t i = 0; i < x_left.size(); ++i) {
            auto start0 = high_resolution_clock::now();
            auto left_img = reshape_28x14(x_left[i]);
            // auto right_img = reshape_28x14(x_right[i]);
            Float Label = Float(y[i],ALICE);
            Vector1D featA = localA.forward(left_img);
            // Vector1D featB = localB.forward(right_img);
            int dim = featA.size(); 
            vector<Float> Out_alice(dim), Out_bob(dim);
            for (int j = 0; j < dim; ++j) {
                Out_alice[j] = Float(static_cast<float>(featA[j]), ALICE);  
                Out_bob[j]   = Float(0.0f, BOB);                                  
            }
            Float Global_out = global_model.forward_emp(Out_alice, Out_bob);
            Float grad_avg = compute_logistic_gradient_emp_one(Global_out,Label);
            auto [Grad_alice, Grad_bob] =global_model.backward_emp(grad_avg, Out_alice,Out_bob);
            cout<<"the size of Grad_alice: "<<Grad_alice.size()<<endl;
            // localA.local_cnn_backward_emp(Grad_alice,ALICE,ALICE);
            auto end0 = high_resolution_clock::now();
            cout<< "[ALICE] Each batch forward time cost:"  << duration_cast<milliseconds>(end0 - start0).count() << " ms" << endl;
            cout<<"the "<<i<<"th sample"<<endl;
            // double pred = global.forward(featA, featB);
            // double loss = -(label * log(pred + 1e-8) + (1 - label) * log(1 - pred + 1e-8));
            // total_loss += loss;
            // auto [gradA, gradB] = global.backward(featA, featB, label);
            // localA.backward(gradA);
            // localB.backward(gradB);
        }

    }
    return 0;
}
