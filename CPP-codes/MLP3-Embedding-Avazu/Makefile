
CXX = g++
CXXFLAGS = -O2 -Wall -std=c++17


# TARGET = main
TARGET = main-batch

# SRCS = main.cpp
SRCS = main-batch.cpp

OBJS = $(SRCS:.cpp=.o)


all: $(TARGET)


$(TARGET): $(OBJS)
	$(CXX) $(CXXFLAGS) -o $@ $^


%.o: %.cpp
	$(CXX) $(CXXFLAGS) -c $< -o $@

clean:
	rm -f $(TARGET) $(OBJS)
