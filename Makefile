NVCC = nvcc
NVCCFLAGS = -O3 -std=c++17 -Xcompiler -Wall
INCLUDES = -I./src $(shell pkg-config --cflags opencv4)
LIBS = $(shell pkg-config --libs opencv4) -lnppig -lnppc

TARGET = batch_processor
SRCS = src/main.cu src/image_processor.cu

all: $(TARGET)

$(TARGET): $(SRCS)
	$(NVCC) $(NVCCFLAGS) $(INCLUDES) -o $(TARGET) $(SRCS) $(LIBS)

clean:
	rm -f $(TARGET)
