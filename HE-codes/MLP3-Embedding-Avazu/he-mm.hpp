#pragma once
#include <vector>
#include <cmath>
#include <cstdint>
#include <iostream>
#include "include.hpp"  // 提供 LWE32_KeyGen, LWE32_Enc, LWE32_Dec, LWE32_Plain_Multi_ct 等函数

using namespace std;

// === 参数结构体 ===
struct HEParams {
    int n;                 // 向量维度
    int64_t q;             // 密文模数
    int64_t t;             // 明文模数上限
    double var;            // 噪声方差
    int64_t scale;         // 定点缩放因子
    int* sk;               // 密钥
};
// 将 sk 保存到 path 对应的文件，二进制格式
void save_sk_binary(const HEParams& params, const std::string& path) {
    std::ofstream ofs(path, std::ios::binary);
    if (!ofs) {
        throw std::runtime_error("无法打开文件写入私钥: " + path);
    }

    // 写入向量长度
    ofs.write(reinterpret_cast<const char*>(&params.n), sizeof(int));

    // 写入实际私钥数组内容
    ofs.write(reinterpret_cast<const char*>(params.sk), params.n * sizeof(int));
    
    ofs.close();
}


// 加载 sk 从保存的 path 对应的文件，二进制格式
void load_sk_binary(HEParams& params, const std::string& path) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) {
        throw std::runtime_error("无法打开私钥文件: " + path);
    }

    // 读取向量长度
    int n = 0;
    ifs.read(reinterpret_cast<char*>(&n), sizeof(int));

    // 释放旧 sk（如有）
    if (params.sk != nullptr) {
        delete[] params.sk;
    }

    // 分配新 sk 并读取内容
    int* sk = new int[n];
    ifs.read(reinterpret_cast<char*>(sk), n * sizeof(int));

    // 设置到参数结构体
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
    // params.q = 8388608;          // 2^23 
    params.q = (1 << 30);    // 足够安全且兼容 32-bit rand()
    params.t = 65537; //2748779069441;
    params.var = 3;
    params.scale = 1e3;

    const std::string sk_path = "he_sk.bin";
    std::ifstream ifs(sk_path, std::ios::binary);

    if (ifs) {
        // 文件存在，加载 sk
        int n;
        ifs.read(reinterpret_cast<char*>(&n), sizeof(int));

        int* sk = new int[n];
        ifs.read(reinterpret_cast<char*>(sk), n * sizeof(int));

        params.n = n;
        params.sk = sk;

        ifs.close();
        std::cout << "[HEParams] Loaded secret key from file: " << sk_path << std::endl;
    } else {
        // 文件不存在，生成新 sk 并保存
        params.sk = LWE32_KeyGen(params.n);

        std::ofstream ofs(sk_path, std::ios::binary);
        ofs.write(reinterpret_cast<const char*>(&params.n), sizeof(int));
        ofs.write(reinterpret_cast<const char*>(params.sk), params.n * sizeof(int));
        ofs.close();

        std::cout << "[HEParams] Generated and saved new secret key to file: " << sk_path << std::endl;
    }

    return params;
}
//密文加法
inline vector<int> ciphertext_addition(
    const vector<int>& ct1,
    const vector<int>& ct2,
    const HEParams& params)
{
    // 确保两个密文向量长度一致
    if (ct1.size() != ct2.size()) {
        throw std::runtime_error("Size mismatch in ciphertext_addition.");
    }

    vector<int> result(ct1.size());
    for (size_t i = 0; i < ct1.size(); ++i) {
        // 模数加法，防止溢出
        result[i] = (ct1[i] + ct2[i]) % params.q;
        // 确保非负
        if (result[i] < 0) result[i] += params.q;
    }
    return result;
}

//密文向量加法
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

//*******整数（全部整数）*******
// === 加密整数 ===
inline vector<int> encrypt_scalar(int plaintext, const HEParams& params) {
    return LWE32_Enc(params.q, params.n, params.var, plaintext, params.sk);
}

// === 向量加密（整型）===
inline vector<vector<int>> encrypt_vector(const vector<int>& vec, const HEParams& params) {
    vector<vector<int>> result;
    for (int val : vec)
        result.push_back(encrypt_scalar(val, params));
    return result;
}

// === 解密整数密文 ===
inline int decrypt_scalar(const vector<int>& ciphertext, const HEParams& params) {
    return LWE32_Dec(params.q, params.n, ciphertext, params.sk);
}
// === 解密向量（整型）===
inline vector<int> decrypt_vector(const vector<vector<int>>& ct_vec, const HEParams& params) {
    vector<int> result;
    for (const auto& ct : ct_vec)
        result.push_back(decrypt_scalar(ct, params));
    return result;
}

// === 密文 × 常数（整数）===
inline vector<vector<int>> scalar_multiply(const vector<vector<int>>& ct_vec, int scalar, const HEParams& params) {
    vector<vector<int>> result;
    for (const auto& ct : ct_vec)
        result.push_back(LWE32_Plain_Multi_ct(params.q, params.n, ct, scalar));
    return result;
}

// === 明文向量乘密文向量 ===
inline vector<vector<int>> plaintext_multiply(const vector<vector<int>>& ct_vec, const vector<int>& pt_vec, const HEParams& params) {
    if (ct_vec.size() != pt_vec.size())
        throw std::runtime_error("Size mismatch in plaintext_multiply.");
    vector<vector<int>> result;
    for (size_t i = 0; i < pt_vec.size(); ++i)
        result.push_back(LWE32_Plain_Multi_ct(params.q, params.n, ct_vec[i], pt_vec[i]));
    return result;
}


// === 编码浮点为整数 ===
inline int encode_float(float val, int64_t scale) {
    return static_cast<int>(round(val * scale));
}

// === 解码整数为浮点 ===
inline float decode_int(int val, int64_t scale) {
    return static_cast<float>(val) / scale;
}


// === 加密浮点数 ===
inline vector<int> encrypt_float(float val, const HEParams& params) {
    int encoded = encode_float(val, params.scale);
    return encrypt_scalar(encoded, params);
}

// === 解密浮点密文 ===
inline float decrypt_float(const vector<int>& ciphertext, const HEParams& params) {
    int decoded = decrypt_scalar(ciphertext, params);
    return decode_int(decoded, params.scale);
}


// === 向量加密（浮点）===
inline vector<vector<int>> encrypt_float_vector(const vector<float>& vec, const HEParams& params) {
    vector<vector<int>> result;
    for (float val : vec)
        result.push_back(encrypt_float(val, params));
    return result;
}

// === 解密向量（浮点）===
inline vector<float> decrypt_float_vector(const vector<vector<int>>& ct_vec, const HEParams& params) {
    vector<float> result;
    for (const auto& ct : ct_vec){
        result.push_back(decrypt_float(ct, params));
    }
    return result;
}



// === 浮点明文向量 × 密文向量 === 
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
// === 解密向量（浮点明文向量 × 密文向量）===
inline vector<float> decrypt_float_vector_multiply(const vector<vector<int>>& ct_vec, const HEParams& params) {
    vector<float> result;
    for (const auto& ct : ct_vec){
        result.push_back(decrypt_float(ct, params)/params.scale);
    }
    return result;
}

inline vector<vector<int>> ciphertext_plaintext_matmul(
    const vector<vector<int>>& ct_matrix,              // 密文矩阵：每一行为密文向量
    const vector<vector<float>>& pt_matrix,            // 明文浮点矩阵
    const HEParams& params)
{
    size_t m = ct_matrix.size();           // 密文矩阵行数
    size_t n = ct_matrix[0].size();        // 密文矩阵列数（每个密文向量长度）
    size_t k = pt_matrix[0].size();        // 明文矩阵列数

    // 检查维度一致性
    if (pt_matrix.size() != n)
        throw std::runtime_error("Size mismatch: ct_matrix columns != pt_matrix rows.");

    vector<vector<int>> result(m, vector<int>(params.n, 0));  // 初始化每个密文向量结果

    for (size_t i = 0; i < m; ++i) {
        vector<int> acc(params.n, 0);  // 累加器
        for (size_t j = 0; j < k; ++j) {
            vector<int> partial(params.n, 0);
            for (size_t l = 0; l < n; ++l) {
                int encoded = encode_float(pt_matrix[l][j], params.scale);
                auto mult = LWE32_Plain_Multi_ct(params.q, params.n, {ct_matrix[i][l]}, encoded);
                for (int x = 0; x < params.n; ++x) {
                    partial[x] += mult[x];  // 分量加总
                }
            }
            // 每列计算结束，结果放入结果矩阵
            result[i] = partial;
        }
    }
    return result;
}



