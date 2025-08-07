#ifndef BATCH_DATA_LOADER_H
#define BATCH_DATA_LOADER_H

#include <vector>
#include <string>
#include <Eigen/Dense>
#include <tuple>

class DataLoader {
public:

    DataLoader(const std::string& filename,
               int feature_start,
               int feature_end,
               int label_col,
               bool skip_header,
               size_t batch_size);
    bool has_next() const;

    std::tuple<Eigen::MatrixXd, Eigen::MatrixXd> next_batch();

    void reset();

private:
    std::vector<std::vector<double>> features_;
    std::vector<double> labels_;
    size_t batch_size_;
    size_t current_index_;

    Eigen::MatrixXd vector_to_matrix(const std::vector<std::vector<double>>& data) const;
    Eigen::MatrixXd vector_to_column_matrix(const std::vector<double>& data) const;
};

#endif // BATCH_DATA_LOADER_H
