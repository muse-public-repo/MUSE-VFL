#pragma once
#include <vector>
#include <cmath>
#include <cstdint>
#include <iostream>
#include "include.hpp"  


using namespace std;


struct HEParams {
    int n;                 
    int64_t q;             
    int64_t t;             
    double var;            
    int64_t scale;         
    int* sk;              
};

void save_sk_binary(const HEParams& params, const std::string& path) {
    std::ofstream ofs(path, std::ios::binary);
    if (!ofs) {
        throw std::runtime_error("error: " + path);
    }


    ofs.write(reinterpret_cast<const char*>(&params.n), sizeof(int));


    ofs.write(reinterpret_cast<const char*>(params.sk), params.n * sizeof(int));
    
    ofs.close();
}



void load_sk_binary(HEParams& params, const std::string& path) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) {
        throw std::runtime_error("error: " + path);
    }


    int n = 0;
    ifs.read(reinterpret_cast<char*>(&n), sizeof(int));


    if (params.sk != nullptr) {
        delete[] params.sk;
    }


    int* sk = new int[n];
    ifs.read(reinterpret_cast<char*>(sk), n * sizeof(int));


    params.n = n;
    params.sk = sk;

    ifs.close();
}
inline double safe_x_range(int64_t q, double scale, double max_L_over_V) {
    return static_cast<double>(q) / (scale * scale * std::abs(max_L_over_V));
}

inline HEParams init_default_he_params() {
    HEParams params;
    params.n = 2048;
    params.q = (1 << 30);    
    params.t = 65537; 
    params.var = 3;
    params.scale = 1e3;

    const std::string sk_path = "he_sk.bin";
    std::ifstream ifs(sk_path, std::ios::binary);

    if (ifs) {
        int n;
        ifs.read(reinterpret_cast<char*>(&n), sizeof(int));

        int* sk = new int[n];
        ifs.read(reinterpret_cast<char*>(sk), n * sizeof(int));

        params.n = n;
        params.sk = sk;

        ifs.close();
        std::cout << "[HEParams] Loaded secret key from file: " << sk_path << std::endl;
    } else {
        params.sk = LWE32_KeyGen(params.n);

        std::ofstream ofs(sk_path, std::ios::binary);
        ofs.write(reinterpret_cast<const char*>(&params.n), sizeof(int));
        ofs.write(reinterpret_cast<const char*>(params.sk), params.n * sizeof(int));
        ofs.close();

        // std::cout << "[HEParams] Generated and saved new secret key to file: " << sk_path << std::endl;
    }

    return params;
}

inline vector<int> ciphertext_addition(
    const vector<int>& ct1,
    const vector<int>& ct2,
    const HEParams& params)
{

    if (ct1.size() != ct2.size()) {
        throw std::runtime_error("Size mismatch in ciphertext_addition.");
    }

    vector<int> result(ct1.size());
    for (size_t i = 0; i < ct1.size(); ++i) {

        result[i] = (ct1[i] + ct2[i]) % params.q;

        if (result[i] < 0) result[i] += params.q;
    }
    return result;
}


inline vector<vector<int>> ciphertext_vector_addition(
    const vector<vector<int>>& ctxt1,
    const vector<vector<int>>& ctxt2,
    const HEParams& params)
{
    if (ctxt1.size() != ctxt2.size()) {
        throw std::runtime_error("Ciphertext vector size mismatch.");
    }

    vector<vector<int>> result(ctxt1.size());
    for (size_t i = 0; i < ctxt1.size(); ++i) {
        result[i] = ciphertext_addition(ctxt1[i], ctxt2[i], params);
    }
    return result;
}

inline vector<int> encrypt_scalar(int plaintext, const HEParams& params) {
    return LWE32_Enc(params.q, params.n, params.var, plaintext, params.sk);
}


inline vector<vector<int>> encrypt_vector(const vector<int>& vec, const HEParams& params) {
    vector<vector<int>> result;
    for (int val : vec)
        result.push_back(encrypt_scalar(val, params));
    return result;
}


inline int decrypt_scalar(const vector<int>& ciphertext, const HEParams& params) {
    return LWE32_Dec(params.q, params.n, ciphertext, params.sk);
}

inline vector<int> decrypt_vector(const vector<vector<int>>& ct_vec, const HEParams& params) {
    vector<int> result;
    for (const auto& ct : ct_vec)
        result.push_back(decrypt_scalar(ct, params));
    return result;
}


inline vector<vector<int>> scalar_multiply(const vector<vector<int>>& ct_vec, int scalar, const HEParams& params) {
    vector<vector<int>> result;
    for (const auto& ct : ct_vec)
        result.push_back(LWE32_Plain_Multi_ct(params.q, params.n, ct, scalar));
    return result;
}

inline vector<vector<int>> plaintext_multiply(const vector<vector<int>>& ct_vec, const vector<int>& pt_vec, const HEParams& params) {
    if (ct_vec.size() != pt_vec.size())
        throw std::runtime_error("Size mismatch in plaintext_multiply.");
    vector<vector<int>> result;
    for (size_t i = 0; i < pt_vec.size(); ++i)
        result.push_back(LWE32_Plain_Multi_ct(params.q, params.n, ct_vec[i], pt_vec[i]));
    return result;
}

inline int encode_float(float val, int64_t scale) {
    return static_cast<int>(round(val * scale));
}

inline float decode_int(int val, int64_t scale) {
    return static_cast<float>(val) / scale;
}

inline vector<int> encrypt_float(float val, const HEParams& params) {
    int encoded = encode_float(val, params.scale);
    return encrypt_scalar(encoded, params);
}

inline float decrypt_float(const vector<int>& ciphertext, const HEParams& params) {
    int decoded = decrypt_scalar(ciphertext, params);
    return decode_int(decoded, params.scale);
}

inline vector<vector<int>> encrypt_float_vector(const vector<float>& vec, const HEParams& params) {
    vector<vector<int>> result;
    for (float val : vec)
        result.push_back(encrypt_float(val, params));
    return result;
}

inline vector<float> decrypt_float_vector(const vector<vector<int>>& ct_vec, const HEParams& params) {
    vector<float> result;
    for (const auto& ct : ct_vec){
        result.push_back(decrypt_float(ct, params));
    }
    return result;
}

 
inline vector<vector<int>> plaintext_float_multiply(const vector<vector<int>>& ct_vec, const vector<float>& pt_vec, const HEParams& params) {
    if (ct_vec.size() != pt_vec.size())
        throw std::runtime_error("Size mismatch in plaintext_float_multiply.");
    vector<vector<int>> result;
    for (size_t i = 0; i < pt_vec.size(); ++i) {
        int encoded = encode_float(pt_vec[i], params.scale);
        result.push_back(LWE32_Plain_Multi_ct(params.q, params.n, ct_vec[i], encoded));
    }
    return result;
}
inline vector<float> decrypt_float_vector_multiply(const vector<vector<int>>& ct_vec, const HEParams& params) {
    vector<float> result;
    for (const auto& ct : ct_vec){
        result.push_back(decrypt_float(ct, params)/params.scale);
    }
    return result;
}

inline vector<vector<int>> ciphertext_plaintext_matmul(
    const vector<vector<int>>& ct_matrix,             
    const vector<vector<float>>& pt_matrix,           
    const HEParams& params)
{
    size_t m = ct_matrix.size();           
    size_t n = ct_matrix[0].size();        
    size_t k = pt_matrix[0].size();       

    if (pt_matrix.size() != n)
        throw std::runtime_error("Size mismatch: ct_matrix columns != pt_matrix rows.");

    vector<vector<int>> result(m, vector<int>(params.n, 0));  

    for (size_t i = 0; i < m; ++i) {
        vector<int> acc(params.n, 0); 
        for (size_t j = 0; j < k; ++j) {
            vector<int> partial(params.n, 0);
            for (size_t l = 0; l < n; ++l) {
                int encoded = encode_float(pt_matrix[l][j], params.scale);
                auto mult = LWE32_Plain_Multi_ct(params.q, params.n, {ct_matrix[i][l]}, encoded);
                for (int x = 0; x < params.n; ++x) {
                    partial[x] += mult[x];  
                }
            }
            result[i] = partial;
        }
    }
    return result;
}



