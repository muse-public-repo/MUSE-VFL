#include <fstream>
#include <sstream>
#include <vector>
#include <cassert>

std::vector<std::vector<float>> read_csv_matrix(const std::string& filename) {
    std::ifstream file(filename);
    std::vector<std::vector<float>> data;
    std::string line;

    while (std::getline(file, line)) {
        if (line.empty()) continue;  
        std::stringstream ss(line);
        std::vector<float> row;
        std::string cell;
        while (std::getline(ss, cell, ',')) {
            try {
                row.push_back(std::stof(cell));
            } catch (...) {
                row.push_back(0.0f); 
            }
        }
        data.push_back(row);
    }
    return data;
}

std::vector<int> read_csv_labels(const std::string& filename) {
    std::ifstream file(filename);
    std::vector<int> labels;
    std::string line;
    while (std::getline(file, line)) {
        try {
            labels.push_back(std::stoi(line));
        } catch (...) {
            labels.push_back(0); 
        }
    }
    return labels;
}

std::vector<std::vector<double>> reshape_28x14(const std::vector<float> &flat) {
    assert(flat.size() == 28 * 14);
    std::vector<std::vector<double>> image(28, std::vector<double>(14));
    for (int i = 0; i < 28; ++i)
        for (int j = 0; j < 14; ++j)
            image[i][j] = flat[i * 14 + j];
    return image;
}
