CXX = g++
EIGEN_DIR = /usr/include/eigen3
EMP_DIR = /home/mengmeng/2025/emp
CXXFLAGS = -std=c++17 -O2 -Wall -maes -msse2 -msse4.1 -mavx -march=native \
    -I$(EIGEN_DIR) -I./include -I/usr/local/include\
    -I$(EMP_DIR)/emp-tool -I$(EMP_DIR)/emp-sh2pc -I$(EMP_DIR)/emp-ot -I.
LDFLAGS = -L$(EMP_DIR)/emp-tool -lemp-tool -lssl -lcrypto -lpthread

OBJS_COMMON = data_load.o 

all: alice bob 

alice: alice.cpp $(OBJS_COMMON)
	$(CXX) $(CXXFLAGS) -o alice alice.cpp $(OBJS_COMMON) $(LDFLAGS)
bob: bob.cpp $(OBJS_COMMON)
	$(CXX) $(CXXFLAGS) -o bob bob.cpp $(OBJS_COMMON) $(LDFLAGS)
data_load.o: data_load.cpp data_load.hpp
	$(CXX) $(CXXFLAGS) -c data_load.cpp
clean:
	rm -f alice bob *.o
