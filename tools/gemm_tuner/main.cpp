#include <CL/cl.h>
#include <iostream>
#include <vector>
#include <string>
#include <fstream>
#include <chrono>
#include <algorithm>
#include <iomanip>
#include <memory>
#include <cstring>
#include <limits>
#include <cmath>
// #include "general_gemm.h"
#include "splitk_gemm.h"
#include "half.hpp"

// OpenCL ì—ëŸ¬ ì²´í¬ ë§¤í¬ë¡œ
#define CHECK_CL_ERROR(err) \
    if (err != CL_SUCCESS) { \
        std::cerr << "OpenCL ì—ëŸ¬ " << err << " at line " << __LINE__ << std::endl; \
        return err; \
    }

// ë² ìŠ¤íŠ¸ ì»¤ë„ ì„¤ì • ì €ìž¥ìš© êµ¬ì¡°ì²´
struct BestKernelConfig {
    size_t TILE_N, TILE_M, TILE_K;
    size_t WG_N, WG_M;
    size_t WI_N, WI_M, WI_K;
    size_t DIM_N, DIM_M, DIM_K;
    double time;
    double gflops;
    std::string compile_opts;
    
    BestKernelConfig() : time(std::numeric_limits<double>::max()), gflops(0.0) {}
};

// ì „ë°© ì„ ì–¸
void cpu_gemm_int4(const std::vector<float>& input, 
                   const std::vector<uint8_t>& weight, 
                   const std::vector<float>& scale,
                   std::vector<float>& output,
                   int M, int N, int K);

void compareResults(const std::vector<float>& cpu_output, 
                   const std::vector<float>& gpu_output,
                   int M, int N);

// OpenCL ë¦¬ì†ŒìŠ¤ ì •ë¦¬ë¥¼ ìœ„í•œ RAII í´ëž˜ìŠ¤
class OpenCLContext {
private:
    cl_platform_id platform;
    cl_device_id device;
    cl_context context;
    cl_command_queue queue;

    cl_program program_general_gemm;
    cl_kernel kernel_general_gemm;

    // data
    std::vector<float> input_data;
    std::vector<uint8_t> weight_data;
    std::vector<float> output_data;
    std::vector<float> cpu_output_data;  // CPU ê²°ê³¼ ì €ìž¥ìš©
    std::vector<float> scale_data;
    
    // ë²„í¼ë“¤
    cl_mem input_buffer;
    cl_mem input_image;
    cl_mem output_buffer;
    cl_mem weight_buffer;
    cl_mem scale_buffer;
    
    // ë§¤íŠ¸ë¦­ìŠ¤ í¬ê¸°
    int M, N, K, N_padding, N_no_padding;
    size_t input_size, output_size, weight_size, scale_size;
    
    // ë² ìŠ¤íŠ¸ ì»¤ë„ ì„¤ì •
    BestKernelConfig best_config;
    
public:
    OpenCLContext() : platform(0), device(0), context(0), queue(0), 
                      program_general_gemm(0), kernel_general_gemm(0),
                      input_buffer(0), output_buffer(0), input_image(0),
                      weight_buffer(0), scale_buffer(0) {}
    
    ~OpenCLContext() {
        cleanup();
    }

    static cl_program build_program_from_source(cl_context ctx, cl_device_id dev, const char* program_buffer, const std::string &compile_opts) {
        cl_program p;
        char *program_log;
        size_t program_size;
        size_t log_size;
        int err;

        program_size = strlen(program_buffer);

        p = clCreateProgramWithSource(ctx, 1, (const char**)&program_buffer, &program_size, &err);
        if(err < 0) {
            std::cerr << "OpenCL error creating program(" << err << ")" << std::endl;
            exit(1);
        }

        err = clBuildProgram(p, 0, NULL, compile_opts.c_str(), NULL, NULL);
        if(err < 0) {
            clGetProgramBuildInfo(p, dev, CL_PROGRAM_BUILD_LOG, 0, NULL, &log_size);
            program_log = (char*) malloc(log_size + 1);
            program_log[log_size] = '\0';
            clGetProgramBuildInfo(p, dev, CL_PROGRAM_BUILD_LOG, log_size + 1, program_log, NULL);
            std::cerr << "OpenCL error creating program(" << err << "):\n\n" << program_log << std::endl;
            free(program_log);
            exit(1);
        }

        return p;
    }
    
    int initialize(int m, int n, int k) {
        M = m; N = n; K = k;
        
        // OpenCL í”Œëž«í¼ê³¼ ë””ë°”ì´ìŠ¤ ì´ˆê¸°í™”
        cl_int err;
        
        // í”Œëž«í¼ ì°¾ê¸°
        err = clGetPlatformIDs(1, &platform, nullptr);
        CHECK_CL_ERROR(err);
        
        // GPU ë””ë°”ì´ìŠ¤ ì°¾ê¸°
        err = clGetDeviceIDs(platform, CL_DEVICE_TYPE_GPU, 1, &device, nullptr);
        CHECK_CL_ERROR(err);
        
        // ì»¨í…ìŠ¤íŠ¸ ìƒì„±
        context = clCreateContext(nullptr, 1, &device, nullptr, nullptr, &err);
        CHECK_CL_ERROR(err);
        
        // ì»¤ë§¨ë“œ í ìƒì„±
        queue = clCreateCommandQueue(context, device, CL_QUEUE_PROFILING_ENABLE, &err);
        CHECK_CL_ERROR(err);
        
        // ë²„í¼ í¬ê¸° ê³„ì‚°
        input_size = N * K * sizeof(float);
        output_size = M * N * sizeof(float);
        weight_size = M * K / 2;
        scale_size = M * K / 32 * sizeof(half_float::half);
        
        // ë²„í¼ ìƒì„±
        input_buffer = clCreateBuffer(context, CL_MEM_READ_ONLY, input_size, nullptr, &err);
        CHECK_CL_ERROR(err);
        
        output_buffer = clCreateBuffer(context, CL_MEM_WRITE_ONLY, output_size, nullptr, &err);
        CHECK_CL_ERROR(err);

        weight_buffer = clCreateBuffer(context, CL_MEM_READ_ONLY, weight_size, nullptr, &err);
        CHECK_CL_ERROR(err);

        scale_buffer = clCreateBuffer(context, CL_MEM_READ_ONLY, scale_size, nullptr, &err);
        CHECK_CL_ERROR(err);
        
        cl_image_format img_fmt_1d;
        cl_image_desc img_desc_1d;
        img_fmt_1d = {CL_RGBA, CL_FLOAT};
        memset(&img_desc_1d, 0, sizeof(img_desc_1d));
        img_desc_1d.image_type = CL_MEM_OBJECT_IMAGE1D_BUFFER;
        img_desc_1d.image_width = K * N / 4;
        img_desc_1d.buffer = input_buffer;        
        input_image = clCreateImage(
            context,
            CL_MEM_READ_ONLY,
            &img_fmt_1d,
            &img_desc_1d,
            NULL,
            &err);
        CHECK_CL_ERROR(err);
        
        initializeTestData();
        
        return 0;
    }

    void initializeTestData() {
        input_data.resize(N * K);
        weight_data.resize(M * K / 2);
        output_data.resize(M * N);
        cpu_output_data.resize(M * N);  // CPU ê²°ê³¼ìš©
        scale_data.resize(M * K / 32);

        std::cout << "í…ŒìŠ¤íŠ¸ ë°ì´í„° ì´ˆê¸°í™” ì¤‘..." << std::endl;
        std::cout << "  Input size: " << input_data.size() << " elements (" << input_size << " bytes)" << std::endl;
        std::cout << "  Weight size: " << weight_data.size() << " bytes" << std::endl;
        std::cout << "  Scale size: " << scale_data.size() << " elements" << std::endl;

        // ê³ ì • ì‹œë“œë¡œ ìž¬í˜„ ê°€ëŠ¥í•œ ê²°ê³¼
        srand(42);

        for(int i = 0; i < N; i++){
            for(int j = 0; j < K; j++){
                input_data[i*K + j] = static_cast<float>(rand()) / static_cast<float>(RAND_MAX);
            }
        }

        for (size_t i = 0; i < weight_data.size(); i++) {
            uint8_t val1 = rand() % 16;
            uint8_t val2 = rand() % 16;
            weight_data[i] = val1 | (val2 << 4);
        }

        for (size_t i = 0; i < scale_data.size(); i++) {
            scale_data[i] = 0.001f + 0.099f * static_cast<float>(rand()) / static_cast<float>(RAND_MAX);
        }
        
        std::cout << "ëžœë¤ ë°ì´í„° ìƒì„± ì™„ë£Œ" << std::endl;

        cl_int err;

        err = clEnqueueWriteBuffer(queue, input_buffer, CL_TRUE, 0, input_size, 
                                input_data.data(), 0, nullptr, nullptr);
        if (err != CL_SUCCESS) {
            std::cerr << "ìž…ë ¥ ë²„í¼ ì“°ê¸° ì‹¤íŒ¨: " << err << std::endl;
            return;
        }

        err = clEnqueueWriteBuffer(queue, weight_buffer, CL_TRUE, 0, weight_size, 
                                weight_data.data(), 0, nullptr, nullptr);
        if (err != CL_SUCCESS) {
            std::cerr << "ê°€ì¤‘ì¹˜ ë²„í¼ ì“°ê¸° ì‹¤íŒ¨: " << err << std::endl;
            return;
        }

        std::vector<half_float::half> scale_half(scale_data.size());
        for (size_t i = 0; i < scale_data.size(); i++) {
            scale_half[i] = half_float::half(scale_data[i]);
        }
        
        err = clEnqueueWriteBuffer(queue, scale_buffer, CL_TRUE, 0, 
                                scale_data.size() * sizeof(half_float::half), 
                                scale_half.data(), 0, nullptr, nullptr);
        if (err != CL_SUCCESS) {
            std::cerr << "ìŠ¤ì¼€ì¼ ë²„í¼ ì“°ê¸° ì‹¤íŒ¨: " << err << std::endl;
            return;
        }
        std::cout << "GPU ë²„í¼ ì´ˆê¸°í™” ì™„ë£Œ" << std::endl;
    }
    
    void cleanup() {
        if (output_buffer) clReleaseMemObject(output_buffer);
        if (input_buffer) clReleaseMemObject(input_buffer);
        if (input_image) clReleaseMemObject(input_image);
        if (weight_buffer) clReleaseMemObject(weight_buffer);
        if (scale_buffer) clReleaseMemObject(scale_buffer);
        if (program_general_gemm) clReleaseProgram(program_general_gemm);
        if (kernel_general_gemm) clReleaseKernel(kernel_general_gemm);
        if (queue) clReleaseCommandQueue(queue);
        if (context) clReleaseContext(context);
    }

    double runKernel(cl_kernel kernel, size_t global_size[3], size_t local_size[3]) {
        cl_int err;

        err = clSetKernelArg(kernel, 0, sizeof(cl_mem), &weight_buffer);
        CHECK_CL_ERROR(err);
        err = clSetKernelArg(kernel, 1, sizeof(cl_mem), &scale_buffer);
        CHECK_CL_ERROR(err);
        err = clSetKernelArg(kernel, 2, sizeof(cl_mem), &input_image);
        CHECK_CL_ERROR(err);
        err = clSetKernelArg(kernel, 3, sizeof(cl_mem), &output_buffer);
        CHECK_CL_ERROR(err);
        err = clSetKernelArg(kernel, 4, sizeof(int), &K);
        CHECK_CL_ERROR(err);
        err = clSetKernelArg(kernel, 5, sizeof(int), &M);
        CHECK_CL_ERROR(err);
        err = clSetKernelArg(kernel, 6, sizeof(int), &N);
        CHECK_CL_ERROR(err);

        
        // ì´ë²¤íŠ¸ ìƒì„±
        cl_event event;
        
        // ì»¤ë„ ì‹¤í–‰
        err = clEnqueueNDRangeKernel(queue, kernel, 3, nullptr, global_size, local_size, 0, nullptr, &event);
        CHECK_CL_ERROR(err);
        
        // ì™„ë£Œ ëŒ€ê¸°
        err = clWaitForEvents(1, &event);
        CHECK_CL_ERROR(err);
        
        // ì‹¤í–‰ ì‹œê°„ ì¸¡ì •
        cl_ulong start_time, end_time;
        err = clGetEventProfilingInfo(event, CL_PROFILING_COMMAND_START, sizeof(cl_ulong), &start_time, nullptr);
        CHECK_CL_ERROR(err);
        err = clGetEventProfilingInfo(event, CL_PROFILING_COMMAND_END, sizeof(cl_ulong), &end_time, nullptr);
        CHECK_CL_ERROR(err);
        
        clReleaseEvent(event);
        
        return (end_time - start_time) / 1000000.0; // ms ë‹¨ìœ„ë¡œ ë³€í™˜
    }
    
    void tuneKernel() {
        std::cout << "=== OpenCL GEMM Work Size íŠœë‹ ===" << std::endl;
        std::cout << "ë§¤íŠ¸ë¦­ìŠ¤ í¬ê¸°: " << M << " x " << K << " x " << N << std::endl;
        
        size_t max_work_group_size;
        cl_int err = clGetDeviceInfo(device, CL_DEVICE_MAX_WORK_GROUP_SIZE, 
                                    sizeof(size_t), &max_work_group_size, nullptr);
        if (err != CL_SUCCESS) {
            std::cerr << "ë””ë°”ì´ìŠ¤ ì •ë³´ ì¡°íšŒ ì‹¤íŒ¨" << std::endl;
            return;
        }
        
        size_t max_work_item_sizes[3];
        err = clGetDeviceInfo(device, CL_DEVICE_MAX_WORK_ITEM_SIZES, 
                             sizeof(max_work_item_sizes), max_work_item_sizes, nullptr);
        if (err != CL_SUCCESS) {
            std::cerr << "ë””ë°”ì´ìŠ¤ ì •ë³´ ì¡°íšŒ ì‹¤íŒ¨" << std::endl;
            return;
        }

        // if(N == 1){
        //     size_t TILE_N = 1;
        //     size_t TILE_M = 8;
        //     size_t TILE_K = 4;
            
        //     for (size_t DIM_N = 0; DIM_N < 1; DIM_N++) {
        //         size_t DIM_M = (DIM_N == 0) ? 1 : 0;
        //         size_t DIM_K = 2;
        //         for (size_t WI_N = 1; WI_N <= (N+TILE_N-1) / TILE_N; WI_N *= 2) {
        //             size_t WG_N = (N+TILE_N-1) / TILE_N / WI_N;
        //             for (size_t WI_M = 1; WI_M <= M / TILE_M; WI_M *= 2) {
        //                 size_t WG_M = M / TILE_M / WI_M;
        //                 for (size_t WI_K = 1; WI_K <= 64; WI_K *= 2) {
        //                     size_t num_thread_per_group = WI_N * WI_M * WI_K;
        //                     size_t total_thread = num_thread_per_group * WG_N * WG_M;
        //                     if (total_thread < 1024 || num_thread_per_group < 64 || num_thread_per_group >= 1024) {
        //                         continue;
        //                     }
                            
        //                     std::cout << "TILE_N(" << DIM_N << "): " << TILE_N << ", TILE_M(" << DIM_M << "): " << TILE_M 
        //                             << ", TILE_K(" << DIM_K << "): " << TILE_K << ", WG_N: " << WG_N 
        //                             << ", WG_M: " << WG_M << ", WI_N: " << WI_N << ", WI_M: " << WI_M 
        //                             << ", WI_K: " << WI_K << std::endl;

        //                     std::string compile_opts = "-cl-mad-enable -cl-unsafe-math-optimizations -cl-finite-math-only -cl-fast-relaxed-math ";
        //                     compile_opts += " -D TILE_N=" + std::to_string(TILE_N);
        //                     compile_opts += " -D TILE_M=" + std::to_string(TILE_M);
        //                     compile_opts += " -D TILE_K=" + std::to_string(TILE_K);
        //                     compile_opts += " -D WG_N=" + std::to_string(WG_N);
        //                     compile_opts += " -D WG_M=" + std::to_string(WG_M);
        //                     compile_opts += " -D WI_N=" + std::to_string(WI_N);
        //                     compile_opts += " -D WI_M=" + std::to_string(WI_M);
        //                     compile_opts += " -D WI_K=" + std::to_string(WI_K);
        //                     compile_opts += " -D DIM_N=" + std::to_string(DIM_N);
        //                     compile_opts += " -D DIM_M=" + std::to_string(DIM_M);
        //                     compile_opts += " -D DIM_K=" + std::to_string(DIM_K);
        //                     compile_opts += " -D WGS=" + std::to_string(WI_K * WI_M * WI_N);
        //                     compile_opts += " -D USE_N1_KERNEL=1";

        //                     program_general_gemm = build_program_from_source(context, device, OpenCLKernels::SPLITK_GEMM_KERNEL_SOURCE.c_str(), compile_opts);
        //                     kernel_general_gemm = clCreateKernel(program_general_gemm, "kernel_gemv_n1m8k4_buf", &err);
        //                     if (err != CL_SUCCESS) {
        //                         std::cerr << "ì»¤ë„ ìƒì„± ì‹¤íŒ¨" << std::endl;
        //                         clReleaseProgram(program_general_gemm);
        //                         continue;
        //                     }

        //                     size_t global_size[3] = {WG_N*WI_N, WG_M*WI_M, WI_K};
        //                     size_t local_size[3] = {WI_N, WI_M, WI_K};
        //                     if (DIM_N == 1) {
        //                         global_size[0] = WG_M*WI_M;
        //                         global_size[1] = WG_N*WI_N;
        //                         local_size[0] = WI_M;
        //                         local_size[1] = WI_N;
        //                     }

        //                     double time = runKernel(kernel_general_gemm, global_size, local_size);
        //                     double gflops = (2.0 * M * N * K) / (time * 1e6);
                            
        //                     // ë² ìŠ¤íŠ¸ ê²°ê³¼ ì—…ë°ì´íŠ¸
        //                     if (gflops > best_config.gflops) {
        //                         best_config.TILE_N = TILE_N;
        //                         best_config.TILE_M = TILE_M;
        //                         best_config.TILE_K = TILE_K;
        //                         best_config.WG_N = WG_N;
        //                         best_config.WG_M = WG_M;
        //                         best_config.WI_N = WI_N;
        //                         best_config.WI_M = WI_M;
        //                         best_config.WI_K = WI_K;
        //                         best_config.DIM_N = DIM_N;
        //                         best_config.DIM_M = DIM_M;
        //                         best_config.DIM_K = DIM_K;
        //                         best_config.time = time;
        //                         best_config.gflops = gflops;
        //                         best_config.compile_opts = compile_opts;
        //                     }
                            
        //                     std::cout << "Time: " << time << " ms, GFLOPS: " << gflops << std::endl;
        //                     std::cout << "Current Best Time: " << best_config.time << " ms, Best GFLOPS: " << best_config.gflops << std::endl;

        //                     clReleaseKernel(kernel_general_gemm);
        //                     clReleaseProgram(program_general_gemm);
        //                 }
        //             }
        //         }
        //     }
        // }
        // else if(N <= 4){
        if(N <= 1000){    
            size_t TILE_N = 4;
            size_t TILE_M = 8;
            size_t TILE_K = 4;
            
            for (size_t DIM_N = 0; DIM_N < 1; DIM_N++) {
                size_t DIM_M = (DIM_N == 0) ? 1 : 0;
                size_t DIM_K = 2;
                for (size_t WI_N = 1; WI_N <= (N+TILE_N-1) / TILE_N; WI_N *= 2) {
                    size_t WG_N = (N+TILE_N-1) / TILE_N / WI_N;
                    for (size_t WI_M = 1; WI_M <= M / TILE_M; WI_M *= 2) {
                        size_t WG_M = M / TILE_M / WI_M;
                        for (size_t WI_K = 1; WI_K <= 64; WI_K *= 2) {
                            size_t num_thread_per_group = WI_N * WI_M * WI_K;
                            size_t total_thread = num_thread_per_group * WG_N * WG_M;
                            if (total_thread < 1024 || num_thread_per_group < 64 || num_thread_per_group >= 1024) {
                                continue;
                            }
                            
                            std::cout << "TILE_N(" << DIM_N << "): " << TILE_N << ", TILE_M(" << DIM_M << "): " << TILE_M 
                                    << ", TILE_K(" << DIM_K << "): " << TILE_K << ", WG_N: " << WG_N 
                                    << ", WG_M: " << WG_M << ", WI_N: " << WI_N << ", WI_M: " << WI_M 
                                    << ", WI_K: " << WI_K << std::endl;

                            std::string compile_opts = "-cl-mad-enable -cl-unsafe-math-optimizations -cl-finite-math-only -cl-fast-relaxed-math ";
                            compile_opts += " -D TILE_N=" + std::to_string(TILE_N);
                            compile_opts += " -D TILE_M=" + std::to_string(TILE_M);
                            compile_opts += " -D TILE_K=" + std::to_string(TILE_K);
                            compile_opts += " -D WG_N=" + std::to_string(WG_N);
                            compile_opts += " -D WG_M=" + std::to_string(WG_M);
                            compile_opts += " -D WI_N=" + std::to_string(WI_N);
                            compile_opts += " -D DIM_N=" + std::to_string(DIM_N);
                            compile_opts += " -D DIM_M=" + std::to_string(DIM_M);
                            compile_opts += " -D DIM_K=" + std::to_string(DIM_K);
                            compile_opts += " -D WGS=" + std::to_string(WI_K * WI_M * WI_N);
                            compile_opts += " -D USE_N4_KERNEL=1";
                            compile_opts += "-cl-ext=+cl_khr_subgroups,+cl_qcom_reqd_sub_group_size "; 

                            program_general_gemm = build_program_from_source(context, device, OpenCLKernels::SPLITK_GEMM_KERNEL_SOURCE.c_str(), compile_opts);
                            kernel_general_gemm = clCreateKernel(program_general_gemm, "kernel_gemv_n4m8k4_buf", &err);
                            if (err != CL_SUCCESS) {
                                std::cerr << "ì»¤ë„ ìƒì„± ì‹¤íŒ¨" << std::endl;
                                clReleaseProgram(program_general_gemm);
                                continue;
                            }

                            size_t global_size[3] = {WG_N*WI_N, WG_M*WI_M, WI_K};
                            size_t local_size[3] = {WI_N, WI_M, WI_K};
                            if (DIM_N == 1) {
                                global_size[0] = WG_M*WI_M;
                                global_size[1] = WG_N*WI_N;
                                local_size[0] = WI_M;
                                local_size[1] = WI_N;
                            }

                            double time = runKernel(kernel_general_gemm, global_size, local_size);
                            double gflops = (2.0 * M * N * K) / (time * 1e6);
                            
                            // ë² ìŠ¤íŠ¸ ê²°ê³¼ ì—…ë°ì´íŠ¸
                            if (gflops > best_config.gflops) {
                                best_config.TILE_N = TILE_N;
                                best_config.TILE_M = TILE_M;
                                best_config.TILE_K = TILE_K;
                                best_config.WG_N = WG_N;
                                best_config.WG_M = WG_M;
                                best_config.WI_N = WI_N;
                                best_config.WI_M = WI_M;
                                best_config.WI_K = WI_K;
                                best_config.DIM_N = DIM_N;
                                best_config.DIM_M = DIM_M;
                                best_config.DIM_K = DIM_K;
                                best_config.time = time;
                                best_config.gflops = gflops;
                                best_config.compile_opts = compile_opts;
                            }
                            
                            std::cout << "Time: " << time << " ms, GFLOPS: " << gflops << std::endl;
                            std::cout << "Current Best Time: " << best_config.time << " ms, Best GFLOPS: " << best_config.gflops << std::endl;

                            clReleaseKernel(kernel_general_gemm);
                            clReleaseProgram(program_general_gemm);
                        }
                    }
                }
            }
        }
        // else{
        //     size_t TILE_N = 8;
        //     size_t TILE_M = 8;
        //     size_t TILE_K = 4;
            
        //     for (size_t DIM_N = 0; DIM_N < 1; DIM_N++) {
        //         size_t DIM_M = (DIM_N == 0) ? 1 : 0;
        //         size_t DIM_K = 2;
        //         for (size_t WI_N = 1; WI_N <= (N+TILE_N-1) / TILE_N; WI_N *= 2) {
        //             size_t WG_N = (N+TILE_N-1) / TILE_N / WI_N;
        //             for (size_t WI_M = 1; WI_M <= M / TILE_M; WI_M *= 2) {
        //                 size_t WG_M = M / TILE_M / WI_M;
        //                 for (size_t WI_K = 1; WI_K <= 64; WI_K *= 2) {
        //                     size_t num_thread_per_group = WI_N * WI_M * WI_K;
        //                     size_t total_thread = num_thread_per_group * WG_N * WG_M;
        //                     // if (total_thread < 1024 || num_thread_per_group < 64 || num_thread_per_group >= 1024) {
        //                     //     continue;
        //                     // }

        //                     if(WI_M * WI_K > 257) continue;


                            
        //                     std::cout << "TILE_N(" << DIM_N << "): " << TILE_N << ", TILE_M(" << DIM_M << "): " << TILE_M 
        //                             << ", TILE_K(" << DIM_K << "): " << TILE_K << ", WG_N: " << WG_N 
        //                             << ", WG_M: " << WG_M << ", WI_N: " << WI_N << ", WI_M: " << WI_M 
        //                             << ", WI_K: " << WI_K << std::endl;

        //                     std::string compile_opts = "-cl-mad-enable -cl-unsafe-math-optimizations -cl-finite-math-only -cl-fast-relaxed-math ";
        //                     compile_opts += " -D TILE_N=" + std::to_string(TILE_N);
        //                     compile_opts += " -D TILE_M=" + std::to_string(TILE_M);
        //                     compile_opts += " -D TILE_K=" + std::to_string(TILE_K);
        //                     compile_opts += " -D WG_N=" + std::to_string(WG_N);
        //                     compile_opts += " -D WG_M=" + std::to_string(WG_M);
        //                     compile_opts += " -D WI_N=" + std::to_string(WI_N);
        //                     compile_opts += " -D WI_M=" + std::to_string(WI_M);
        //                     compile_opts += " -D WI_K=" + std::to_string(WI_K);
        //                     compile_opts += " -D DIM_N=" + std::to_string(DIM_N);
        //                     compile_opts += " -D DIM_M=" + std::to_string(DIM_M);
        //                     compile_opts += " -D DIM_K=" + std::to_string(DIM_K);
        //                     compile_opts += " -D WGS=" + std::to_string(WI_K * WI_M * WI_N);
        //                     compile_opts += " -D USE_N8_KERNEL=1";
                            

        //                     program_general_gemm = build_program_from_source(context, device, OpenCLKernels::SPLITK_GEMM_KERNEL_SOURCE.c_str(), compile_opts);
        //                     kernel_general_gemm = clCreateKernel(program_general_gemm, "kernel_gemv_n8m8k4_buf", &err);
        //                     if (err != CL_SUCCESS) {
        //                         std::cerr << "ì»¤ë„ ìƒì„± ì‹¤íŒ¨" << std::endl;
        //                         clReleaseProgram(program_general_gemm);
        //                         continue;
        //                     }

        //                     size_t global_size[3] = {WG_N*WI_N, WG_M*WI_M, WI_K};
        //                     size_t local_size[3] = {WI_N, WI_M, WI_K};
        //                     if (DIM_N == 1) {
        //                         global_size[0] = WG_M*WI_M;
        //                         global_size[1] = WG_N*WI_N;
        //                         local_size[0] = WI_M;
        //                         local_size[1] = WI_N;
        //                     }
        //                     N_no_padding = N;

        //                     double time = runKernel(kernel_general_gemm, global_size, local_size);
        //                     double gflops = (2.0 * M * N * K) / (time * 1e6);
                            
        //                     // ë² ìŠ¤íŠ¸ ê²°ê³¼ ì—…ë°ì´íŠ¸
        //                     if (gflops > best_config.gflops) {
        //                         best_config.TILE_N = TILE_N;
        //                         best_config.TILE_M = TILE_M;
        //                         best_config.TILE_K = TILE_K;
        //                         best_config.WG_N = WG_N;
        //                         best_config.WG_M = WG_M;
        //                         best_config.WI_N = WI_N;
        //                         best_config.WI_M = WI_M;
        //                         best_config.WI_K = WI_K;
        //                         best_config.DIM_N = DIM_N;
        //                         best_config.DIM_M = DIM_M;
        //                         best_config.DIM_K = DIM_K;
        //                         best_config.time = time;
        //                         best_config.gflops = gflops;
        //                         best_config.compile_opts = compile_opts;
        //                     }
                            
        //                     std::cout << "Time: " << time << " ms, GFLOPS: " << gflops << std::endl;
        //                     std::cout << "Current Best Time: " << best_config.time << " ms, Best GFLOPS: " << best_config.gflops << std::endl;

        //                     clReleaseKernel(kernel_general_gemm);
        //                     clReleaseProgram(program_general_gemm);
        //                 }
        //             }
        //         }
        //     }
        // }
        
        
        std::cout << "\n=== ë² ìŠ¤íŠ¸ ì»¤ë„ ì„¤ì • ===" << std::endl;
        std::cout << "TILE_N: " << best_config.TILE_N << ", TILE_M: " << best_config.TILE_M 
                 << ", TILE_K: " << best_config.TILE_K << std::endl;
        std::cout << "WG_N: " << best_config.WG_N << ", WG_M: " << best_config.WG_M << std::endl;
        std::cout << "WI_N: " << best_config.WI_N << ", WI_M: " << best_config.WI_M 
                 << ", WI_K: " << best_config.WI_K << std::endl;
        std::cout << "DIM_N: " << best_config.DIM_N << ", DIM_M: " << best_config.DIM_M 
                 << ", DIM_K: " << best_config.DIM_K << std::endl;
        std::cout << "ë² ìŠ¤íŠ¸ ì‹œê°„: " << best_config.time << " ms" << std::endl;
        std::cout << "ë² ìŠ¤íŠ¸ GFLOPS: " << best_config.gflops << std::endl;
        std::cout << "=========================" << std::endl;
    }
};

int main(int argc, char* argv[]) {
    int M = 4096;
    int N = 1;
    int K = 4096;

    if (argc >= 4) {
        M = std::atoi(argv[1]);
        N = std::atoi(argv[2]);
        K = std::atoi(argv[3]);
    } else if(argc == 2) {
        N = std::atoi(argv[1]);
    } else if (argc > 1) {
        std::cout << "ì‚¬ìš©ë²•: " << argv[0] << " [M] [N] [K]" << std::endl;
        std::cout << "  M: ì¶œë ¥ ì±„ë„ (ê¸°ë³¸ê°’: 4096)" << std::endl;
        std::cout << "  N: ë°°ì¹˜ í¬ê¸° (ê¸°ë³¸ê°’: 1)" << std::endl;
        std::cout << "  K: ìž…ë ¥ ì±„ë„ (ê¸°ë³¸ê°’: 4096)" << std::endl;
        std::cout << "ë˜ëŠ”: " << argv[0] << " [N] (Në§Œ ì„¤ì •)" << std::endl;
        std::cout << "ì˜ˆì‹œ: " << argv[0] << " 4096 32 4096" << std::endl;
        return 0;
    }
    
    std::cout << "ë§¤íŠ¸ë¦­ìŠ¤ í¬ê¸°: " << M << " x " << K << " x " << N << std::endl;
    
    // OpenCL ì»¨í…ìŠ¤íŠ¸ ìƒì„±
    OpenCLContext context;
    
    // ì´ˆê¸°í™” ìˆ˜í–‰
    std::cout << "OpenCL ì´ˆê¸°í™” ì¤‘..." << std::endl;
    if (context.initialize(M, N, K) != 0) {
        std::cerr << "OpenCL ì´ˆê¸°í™” ì‹¤íŒ¨" << std::endl;
        return -1;
    }
    
    std::cout << "\níŠœë‹ ì‹œìž‘..." << std::endl;
    context.tuneKernel();

    std::cout << "=== ëª¨ë“  ìž‘ì—… ì™„ë£Œ ===" << std::endl;
    return 0;
}