#include <fstream>     // for ifstream
#include <sstream>     // for stringstream
#include <string>      // for string
#include <vector>      // for vector
#include <iostream>    // for cerr, cout

class CSVDataLoader {
public:
    vector<float> labels;               // [num_samples]
    vector<vector<int>> guest_x;        // [num_samples][8]
    vector<vector<int>> host_x;         // [num_samples][14]

    bool load(const string &guest_path, const string &host_path) {
        ifstream guest_file(guest_path), host_file(host_path);
        if (!guest_file || !host_file) return false;

        string line;

        getline(guest_file, line);
        getline(host_file, line);

        while (getline(guest_file, line)) {
            stringstream ss(line);
            string token;
            vector<int> guest_row;

            getline(ss, token, ',');
            labels.push_back(stof(token));  

            while (getline(ss, token, ','))
                guest_row.push_back(stoi(token));

            guest_x.push_back(guest_row);
        }

        while (getline(host_file, line)) {
            stringstream ss(line);
            string token;
            vector<int> host_row;

            while (getline(ss, token, ','))
                host_row.push_back(stoi(token));

            host_x.push_back(host_row);
        }

        return guest_x.size() == host_x.size();
    }

    size_t size() const {
        return labels.size();
    }
};
