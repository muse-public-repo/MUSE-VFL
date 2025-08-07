#pragma once
#include <string>
#include <vector>

std::vector<std::vector<float>> read_csv_matrix(const std::string& filename);
std::vector<int> read_csv_labels(const std::string& filename);
std::vector<std::vector<double>> reshape_28x14(const std::vector<float>& flat);
