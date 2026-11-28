NVCC = nvcc
NVCCFLAGS = -O3 -std=c++17 -gencode arch=compute_75,code=sm_75 -gencode arch=compute_75,code=compute_75 -Xcompiler -Wall
INCLUDES = -I./src

TARGET = batch_processor
SRCS = src/main.cu src/image_processor.cu

all: $(TARGET)

$(TARGET): $(SRCS)
	$(NVCC) $(NVCCFLAGS) $(INCLUDES) -o $(TARGET) $(SRCS)

clean:
	rm -f $(TARGET)