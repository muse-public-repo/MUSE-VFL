#include "batch_data_loader.h"
#include <fstream>
#include <sstream>
#include <iostream>
#include <stdexcept>

DataLoader::DataLoader(const std::string& filename,
                       int feature_start,
                       int feature_end,
                       int label_col,
                       bool skip_header,
                       size_t batch_size)
    : batch_size_(batch_size), current_index_(0) {

    std::ifstream file(filename);
    if (!file.is_open()) {
        throw std::runtime_error("Unable to open file: " + filename);
    }

    std::string line;
    bool is_first_line = true;

    while (std::getline(file, line)) {
        if (is_first_line && skip_header) {
            is_first_line = false;
            continue;
        }

        std::stringstream ss(line);
        std::string cell;
        std::vector<double> feature_row;
        double label_val = 0.0;
        int col_index = 0;

        while (std::getline(ss, cell, ',')) {
            double val = std::stod(cell);
            if (col_index >= feature_start && col_index <= feature_end) {
                feature_row.push_back(val);
            }
            if (col_index == label_col) {
                label_val = val;
            }
            ++col_index;
        }

        if (!feature_row.empty()) {
            features_.push_back(feature_row);
            labels_.push_back(label_val);
        }
    }
    file.close();
}

bool DataLoader::has_next() const {
    return current_index_ < features_.size();
}

std::tuple<Eigen::MatrixXd, Eigen::MatrixXd> DataLoader::next_batch() {
    size_t end_index = std::min(current_index_ + batch_size_, features_.size());

    std::vector<std::vector<double>> batch_features(features_.begin() + current_index_, features_.begin() + end_index);
    std::vector<double> batch_labels(labels_.begin() + current_index_, labels_.begin() + end_index);

    current_index_ = end_index;
    return {vector_to_matrix(batch_features), vector_to_column_matrix(batch_labels)};
}

void DataLoader::reset() {
    current_index_ = 0;
}

Eigen::MatrixXd DataLoader::vector_to_matrix(const std::vector<std::vector<double>>& data) const {
    if (data.empty()) return Eigen::MatrixXd();
    Eigen::MatrixXd mat(data.size(), data[0].size());
    for (size_t i = 0; i < data.size(); ++i) {
        for (size_t j = 0; j < data[i].size(); ++j) {
            mat(i, j) = data[i][j];
        }
    }
    return mat;
}

Eigen::MatrixXd DataLoader::vector_to_column_matrix(const std::vector<double>& data) const {
    Eigen::MatrixXd mat(data.size(), 1);
    for (size_t i = 0; i < data.size(); ++i) {
        mat(i, 0) = data[i];
    }
    return mat;
}