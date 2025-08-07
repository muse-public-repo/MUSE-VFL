#ifndef DATA_LOADER_H
#define DATA_LOADER_H

#include <vector>
#include <string>
#include <tuple>
#include <fstream>
#include <sstream>
#include <iostream>

std::tuple<std::vector<std::vector<double>>, std::vector<double>>
load_csv_dataset(const std::string& filename, int feature_start, int feature_end, int label_col, bool skip_header) {
    std::vector<std::vector<double>> features;
    std::vector<double> labels;

    std::ifstream file(filename);
    if (!file.is_open()) {
        std::cerr << "Cannot open file: " << filename << std::endl;
        return {features, labels};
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
        double label_value = 0.0;
        int col_index = 0;

        while (std::getline(ss, cell, ',')) {
            if (col_index >= feature_start && col_index <= feature_end) {
                feature_row.push_back(std::stod(cell));
            }
            if (col_index == label_col) {
                label_value = std::stod(cell);
            }
            ++col_index;
        }

        if (feature_row.size() == (feature_end - feature_start + 1)) {
            features.push_back(feature_row);
            labels.push_back(label_value);
        }
    }

    file.close();
    return {features, labels};
}

#endif // DATA_LOADER_H
