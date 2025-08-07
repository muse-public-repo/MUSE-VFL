CXX = g++
# For MAC
CXXFLAGS = -std=c++17 -O2 -Wall -I /usr/local/include/eigen3/

# For Ubuntu
# CXXFLAGS = -std=c++17 -O2 -Wall -I /usr/include/eigen3/

SRCS = main.cpp batch_data_loader.cpp
OBJS = $(SRCS:.cpp=.o)

TARGET = test

all: $(TARGET)


$(TARGET): $(OBJS)
	$(CXX) $(CXXFLAGS) -o $@ $^

%.o: %.cpp
	$(CXX) $(CXXFLAGS) -c $< -o $@

clean:
	rm -f $(OBJS) $(TARGET)

.PHONY: all clean
