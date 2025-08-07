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
        cerr << "Usage: " << argv[0] << " <party: 2 for BOB>" << endl;
        return 1;
    }
    int party = atoi(argv[1]);
    NetIO * io = new NetIO(nullptr, 12345);
    setup_semi_honest(io, party);
    double learning_rate = 0.001;
    int epoches=20;
    int batch_size=32;
    HEParams params = init_default_he_params();
    auto x_left = read_csv_matrix("x_left_train.csv");
    auto x_right = read_csv_matrix("x_right_train.csv");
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
            // auto left_img = reshape_28x14(x_left[i]);
            auto right_img = reshape_28x14(x_right[i]);
            // double label = y[i];
            // Vector1D featA = localA.forward(left_img);
            Vector1D featB = localB.forward(right_img);
            int dim = featB.size(); 
            vector<Float> Out_alice(dim), Out_bob(dim);
            for (int j = 0; j < dim; ++j) {
                Out_alice[j] = Float(0.0f, ALICE); 
                Out_bob[j]   = Float(static_cast<float>(featB[j]), BOB);                                  
            }
            Float Global_out = global_model.forward_emp(Out_alice, Out_bob);
            Float Label=Float(0.0f, ALICE); 
            Float grad_avg = compute_logistic_gradient_emp_one(Global_out,Label);
            auto [Grad_alice, Grad_bob] =global_model.backward_emp(grad_avg, Out_alice,Out_bob);
            auto end0 = high_resolution_clock::now();
            cout<< "[BOB] Each batch forward time cost:"  << duration_cast<milliseconds>(end0 - start0).count() << " ms" << endl;
            // localA.local_cnn_backward_emp(Grad_alice,BOB,ALICE);
            cout<<"the size of Grad_bob: "<<Grad_bob.size()<<endl;
            cout<<"the "<<i<<"th sample"<<endl;
        }

    }
    return 0;
}
