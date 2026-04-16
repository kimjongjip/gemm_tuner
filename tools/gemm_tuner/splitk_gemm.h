// Auto-generated from splitk_gemm.cl
// DO NOT EDIT - 이 파일은 자동 생성되었습니다.

#ifndef SPLITK_GEMM_H
#define SPLITK_GEMM_H

#include <string>

namespace OpenCLKernels {
    const std::string SPLITK_GEMM_KERNEL_SOURCE = R"(
#pragma OPENCL EXTENSION cl_khr_fp16 : enable

// assume
#define QK4_0 32
#define N_SIMDGROUP 4

#define WG_M_IDX get_group_id(DIM_M)
#define WG_N_IDX get_group_id(DIM_N)
#define WG_K_IDX 1
#define WI_M_IDX get_local_id(DIM_M)
#define WI_N_IDX get_local_id(DIM_N)
#define WI_K_IDX get_local_id(DIM_K)

#define M_IDX get_global_id(DIM_M)
#define N_IDX get_global_id(DIM_N)
#define K_IDX get_global_id(DIM_K)

#define WI_K_SIZE get_local_size(DIM_K)
#define LLID get_local_linear_id()

#define UCHAR4_TO_CHAR8(b, scale) \
    wei.s0 = (half)((b.s0 & 15) - 8); \
    wei.s1 = (half)((b.s0 >> 4) - 8); \
    wei.s2 = (half)((b.s1 & 15) - 8); \
    wei.s3 = (half)((b.s1 >> 4) - 8); \
    wei.s4 = (half)((b.s2 & 15) - 8); \
    wei.s5 = (half)((b.s2 >> 4) - 8); \
    wei.s6 = (half)((b.s3 & 15) - 8); \
    wei.s7 = (half)((b.s3 >> 4) - 8); \
    wei = wei * scale;


#ifdef USE_N4_KERNEL
__kernel void kernel_gemv_n4m8k4_buf(
    global const ushort *src0_q,          // Q4_0 weights   [M x K/2], 4bit packed (nibbles)
    global const half   *src0_d,          // scales         [M x (K/32)]
    __read_only  image1d_buffer_t src1,     // B: N x K row-major, pixel = half4 (K/4 픽셀)
    global float *dst,                    // C: N x M, row-major
    int ne00,                               // K
    int ne01,                               // M
    int ne1)                                // N
{
    const int WI_M = get_local_size(1);
    const int WI_K = get_local_size(2);
    const int gid_n = get_global_id(0);
    const int gid_m = get_group_id(1);
    const int lid_m = get_local_id(1);
    const int lid_k = get_local_id(2);
    const int lsz_m = get_local_size(1);
    const int lsz_k = get_local_size(2);

    const int M   = ne01;
    const int K   = ne00;
    const int N   = ne1;
    const int K_4 = K >> 2;

    const int out_b_idx = gid_n << 3;
    const int oc4 = (gid_m * lsz_m + lid_m) << 2;
    const int out_off = oc4 + out_b_idx * M;

    global const ushort *wptr = src0_q + oc4;
    global const half   *sptr = src0_d + oc4;

    const int b_row0_pix = out_b_idx * K_4;

    half4 acc0 = (half4)0, acc1 = (half4)0, acc2 = (half4)0, acc3 = (half4)0;
    half4 acc4 = (half4)0, acc5 = (half4)0, acc6 = (half4)0, acc7 = (half4)0;

    for (int k4 = lid_k; k4 < K_4; k4 += lsz_k) {
        // scale: (k4*4)/32 == k4/8
        const half4 sc = vload4(0, sptr + (k4 >> 3) * M);

        const int p = b_row0_pix + k4;
        const half4 in0 = read_imageh(src1, p + 0*K_4);
        const half4 in1 = read_imageh(src1, p + 1*K_4);
        const half4 in2 = read_imageh(src1, p + 2*K_4);
        const half4 in3 = read_imageh(src1, p + 3*K_4);
        const half4 in4 = read_imageh(src1, p + 4*K_4);
        const half4 in5 = read_imageh(src1, p + 5*K_4);
        const half4 in6 = read_imageh(src1, p + 6*K_4);
        const half4 in7 = read_imageh(src1, p + 7*K_4);

        const ushort4 bits4 = vload4(0, wptr + k4 * M);
        half4 w;

        // nibble j=0
        w.s0 = ((bits4.s0 & 0x000F) - 8) * sc.s0;
        w.s1 = ((bits4.s1 & 0x000F) - 8) * sc.s1;
        w.s2 = ((bits4.s2 & 0x000F) - 8) * sc.s2;
        w.s3 = ((bits4.s3 & 0x000F) - 8) * sc.s3;
        acc0 += (half4)(in0.s0) * w;  // 각 행: 열4개 동시에
        acc1 += (half4)(in1.s0) * w;
        acc2 += (half4)(in2.s0) * w;
        acc3 += (half4)(in3.s0) * w;
        acc4 += (half4)(in4.s0) * w;
        acc5 += (half4)(in5.s0) * w;
        acc6 += (half4)(in6.s0) * w;
        acc7 += (half4)(in7.s0) * w;

        // nibble j=1
        w.s0 = (((bits4.s0 & 0x00F0) >> 4) - 8) * sc.s0;
        w.s1 = (((bits4.s1 & 0x00F0) >> 4) - 8) * sc.s1;
        w.s2 = (((bits4.s2 & 0x00F0) >> 4) - 8) * sc.s2;
        w.s3 = (((bits4.s3 & 0x00F0) >> 4) - 8) * sc.s3;
        acc0 += (half4)(in0.s1) * w;
        acc1 += (half4)(in1.s1) * w;
        acc2 += (half4)(in2.s1) * w;
        acc3 += (half4)(in3.s1) * w;
        acc4 += (half4)(in4.s1) * w;
        acc5 += (half4)(in5.s1) * w;
        acc6 += (half4)(in6.s1) * w;
        acc7 += (half4)(in7.s1) * w;

        // nibble j=2
        w.s0 = (((bits4.s0 & 0x0F00) >> 8) - 8) * sc.s0;
        w.s1 = (((bits4.s1 & 0x0F00) >> 8) - 8) * sc.s1;
        w.s2 = (((bits4.s2 & 0x0F00) >> 8) - 8) * sc.s2;
        w.s3 = (((bits4.s3 & 0x0F00) >> 8) - 8) * sc.s3;
        acc0 += (half4)(in0.s2) * w;
        acc1 += (half4)(in1.s2) * w;
        acc2 += (half4)(in2.s2) * w;
        acc3 += (half4)(in3.s2) * w;
        acc4 += (half4)(in4.s2) * w;
        acc5 += (half4)(in5.s2) * w;
        acc6 += (half4)(in6.s2) * w;
        acc7 += (half4)(in7.s2) * w;

        // nibble j=3
        w.s0 = (((bits4.s0 & 0xF000) >> 12) - 8) * sc.s0;
        w.s1 = (((bits4.s1 & 0xF000) >> 12) - 8) * sc.s1;
        w.s2 = (((bits4.s2 & 0xF000) >> 12) - 8) * sc.s2;
        w.s3 = (((bits4.s3 & 0xF000) >> 12) - 8) * sc.s3;
        acc0 += (half4)(in0.s3) * w;
        acc1 += (half4)(in1.s3) * w;
        acc2 += (half4)(in2.s3) * w;
        acc3 += (half4)(in3.s3) * w;
        acc4 += (half4)(in4.s3) * w;
        acc5 += (half4)(in5.s3) * w;
        acc6 += (half4)(in6.s3) * w;
        acc7 += (half4)(in7.s3) * w;
    }

    __local half4 sum0[WGS], sum1[WGS], sum2[WGS], sum3[WGS];
    __local half4 sum4[WGS], sum5[WGS], sum6[WGS], sum7[WGS];

    if (lsz_k == 1) {
        __global float *outp = dst + out_off;
        if (out_b_idx + 0 < N) vstore4(convert_float4(acc0), 0, outp + 0*M);
        if (out_b_idx + 1 < N) vstore4(convert_float4(acc1), 0, outp + 1*M);
        if (out_b_idx + 2 < N) vstore4(convert_float4(acc2), 0, outp + 2*M);
        if (out_b_idx + 3 < N) vstore4(convert_float4(acc3), 0, outp + 3*M);
        if (out_b_idx + 4 < N) vstore4(convert_float4(acc4), 0, outp + 4*M);
        if (out_b_idx + 5 < N) vstore4(convert_float4(acc5), 0, outp + 5*M);
        if (out_b_idx + 6 < N) vstore4(convert_float4(acc6), 0, outp + 6*M);
        if (out_b_idx + 7 < N) vstore4(convert_float4(acc7), 0, outp + 7*M);
    } else {
        const int slot = lid_m * lsz_k + lid_k;
        sum0[slot] = acc0; sum1[slot] = acc1; sum2[slot] = acc2; sum3[slot] = acc3;
        sum4[slot] = acc4; sum5[slot] = acc5; sum6[slot] = acc6; sum7[slot] = acc7;
        barrier(CLK_LOCAL_MEM_FENCE);

        for (int stride = lsz_k >> 1; stride > 0; stride >>= 1) {
            if (lid_k < stride) {
                const int my_slot = lid_m * lsz_k + lid_k;
                const int partner_slot = lid_m * lsz_k + (lid_k + stride);
                sum0[my_slot] += sum0[partner_slot];
                sum1[my_slot] += sum1[partner_slot];
                sum2[my_slot] += sum2[partner_slot];
                sum3[my_slot] += sum3[partner_slot];
                sum4[my_slot] += sum4[partner_slot];
                sum5[my_slot] += sum5[partner_slot];
                sum6[my_slot] += sum6[partner_slot];
                sum7[my_slot] += sum7[partner_slot];
            }
            barrier(CLK_LOCAL_MEM_FENCE);
        }

        if (lid_k == 0) {
            const int final_slot = lid_m * lsz_k;
            __global float *outp = dst + out_off;
            if (out_b_idx + 0 < N) vstore4(convert_float4(sum0[final_slot]), 0, outp + 0*M);
            if (out_b_idx + 1 < N) vstore4(convert_float4(sum1[final_slot]), 0, outp + 1*M);
            if (out_b_idx + 2 < N) vstore4(convert_float4(sum2[final_slot]), 0, outp + 2*M);
            if (out_b_idx + 3 < N) vstore4(convert_float4(sum3[final_slot]), 0, outp + 3*M);
            if (out_b_idx + 4 < N) vstore4(convert_float4(sum4[final_slot]), 0, outp + 4*M);
            if (out_b_idx + 5 < N) vstore4(convert_float4(sum5[final_slot]), 0, outp + 5*M);
            if (out_b_idx + 6 < N) vstore4(convert_float4(sum6[final_slot]), 0, outp + 6*M);
            if (out_b_idx + 7 < N) vstore4(convert_float4(sum7[final_slot]), 0, outp + 7*M);
        }
    }
}
#endif


#ifdef USE_N1_KERNEL
__kernel void kernel_gemv_n1m8k4_buf(
        global uchar * src0_q,  // weight 4bit
        global half  * src0_d,  // weight scales
        __read_only  image1d_buffer_t src1,    //input
        global float * dst,     // output
        int ne00,               // K
        int ne01,               // M
        int ne1)                // N 
{
    const int oc = M_IDX;
    const int out_b_idx = N_IDX << 2;
    const int oc8 = oc << 3;

    const int N = ne1;
    const int K = ne00;
    const int M = ne01;
    const int K_4 = K / 4;

    const int input_offset = out_b_idx * K_4;
    const int output_offset = oc8 + out_b_idx * M;
    const int weight_offset = oc * K_4 * 16;

    // Assign sum value
    half8 out0 = 0, out1 = 0, out2 = 0, out3 = 0;
    #if WI_K > 1
    __local half8 sum0[WGS];
    #endif

    for (int k = K_IDX; k < K_4; k += WI_K_SIZE) {
        half8 scale = vload8(0, src0_d + oc8 + (k / 8) * M);
        half8 wei;
        
        half4 in0 = read_imageh(src1, (input_offset + k));
        
        uchar16 charWeights = vload16(k, src0_q + weight_offset);
        {
            UCHAR4_TO_CHAR8(charWeights.s0123, scale);
            out0 = mad((half8)in0.s0, wei, out0);
        }
        {
            UCHAR4_TO_CHAR8(charWeights.s4567, scale);
            out0 = mad((half8)in0.s1, wei, out0);
        }
        {
            UCHAR4_TO_CHAR8(charWeights.s89ab, scale);
            out0 = mad((half8)in0.s2, wei, out0);
        }
        {
            UCHAR4_TO_CHAR8(charWeights.scdef, scale);
            out0 = mad((half8)in0.s3, wei, out0);
        }
    }

    // reduce
    #if WI_K > 1
    sum0[LLID] = out0;
    barrier(CLK_LOCAL_MEM_FENCE);
    
    for (int i = WGS/2; i >= WGS/WI_K_SIZE; i /= 2) {
        if (LLID < i) {
            sum0[LLID] = sum0[LLID] + sum0[LLID + i];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    // output
    if (WI_K_IDX == 0) {
        dst = (global float*)((global char*)dst ) + output_offset;
        vstore8(convert_float8(sum0[LLID]), 0, dst);
    }
    #else
    dst = (global float*)((global char*)dst ) + output_offset;
    vstore8(convert_float8(out0), 0, dst);
    #endif
}
#endif

#ifdef USE_N8_KERNEL
__kernel void kernel_gemv_n8m8k4_buf(
        global uchar * src0_q,  // weight 4bit
        global half  * src0_d,  // weight scales
        __read_only  image1d_buffer_t src1,    //input
        global float * dst,     // output
        int ne00,               // K
        int ne01,               // M
        int ne1)                // N 
{
    const int oc = M_IDX;
    const int out_b_idx = N_IDX << 3;  // 8ê°œì”© ì²˜ë¦¬
    const int oc8 = oc << 3;

    const int N = ne1;
    const int K = ne00;
    const int M = ne01;
    const int K_4 = K / 4;

    const int input_offset = out_b_idx * K_4;
    const int output_offset = oc8 + out_b_idx * M;
    const int weight_offset = oc * K_4 * 16;

    // 8ê°œ ëª¨ë‘ ì„ ì–¸
    half8 out0 = 0, out1 = 0, out2 = 0, out3 = 0;
    half8 out4 = 0, out5 = 0, out6 = 0, out7 = 0;
    
    #if WI_K > 1
    __local half8 sum0[WGS];
    __local half8 sum1[WGS];
    __local half8 sum2[WGS];
    __local half8 sum3[WGS];
    __local half8 sum4[WGS];
    __local half8 sum5[WGS];
    __local half8 sum6[WGS];
    __local half8 sum7[WGS];
    #endif

    // í•œ ë²ˆì˜ ë£¨í”„ì—ì„œ 8ê°œ ëª¨ë‘ ì²˜ë¦¬
    for (int k = K_IDX; k < K_4; k += WI_K_SIZE) {
        half8 scale = vload8(0, src0_d + oc8 + (k / 8) * M);
        half8 wei;
        
        // 8ê°œ input ëª¨ë‘ ë¡œë“œ
        half4 in0 = read_imageh(src1, (input_offset + k));
        half4 in1 = read_imageh(src1, (input_offset + k + K_4));
        half4 in2 = read_imageh(src1, (input_offset + k + K_4 * 2));
        half4 in3 = read_imageh(src1, (input_offset + k + K_4 * 3));
        half4 in4 = read_imageh(src1, (input_offset + k + K_4 * 4));
        half4 in5 = read_imageh(src1, (input_offset + k + K_4 * 5));
        half4 in6 = read_imageh(src1, (input_offset + k + K_4 * 6));
        half4 in7 = read_imageh(src1, (input_offset + k + K_4 * 7));
        
        uchar16 charWeights = vload16(k, src0_q + weight_offset);
        
        {
            UCHAR4_TO_CHAR8(charWeights.s0123, scale);
            out0 = mad((half8)in0.s0, wei, out0);
            out1 = mad((half8)in1.s0, wei, out1);
            out2 = mad((half8)in2.s0, wei, out2);
            out3 = mad((half8)in3.s0, wei, out3);
            out4 = mad((half8)in4.s0, wei, out4);
            out5 = mad((half8)in5.s0, wei, out5);
            out6 = mad((half8)in6.s0, wei, out6);
            out7 = mad((half8)in7.s0, wei, out7);
        }
        {
            UCHAR4_TO_CHAR8(charWeights.s4567, scale);
            out0 = mad((half8)in0.s1, wei, out0);
            out1 = mad((half8)in1.s1, wei, out1);
            out2 = mad((half8)in2.s1, wei, out2);
            out3 = mad((half8)in3.s1, wei, out3);
            out4 = mad((half8)in4.s1, wei, out4);
            out5 = mad((half8)in5.s1, wei, out5);
            out6 = mad((half8)in6.s1, wei, out6);
            out7 = mad((half8)in7.s1, wei, out7);
        }
        {
            UCHAR4_TO_CHAR8(charWeights.s89ab, scale);
            out0 = mad((half8)in0.s2, wei, out0);
            out1 = mad((half8)in1.s2, wei, out1);
            out2 = mad((half8)in2.s2, wei, out2);
            out3 = mad((half8)in3.s2, wei, out3);
            out4 = mad((half8)in4.s2, wei, out4);
            out5 = mad((half8)in5.s2, wei, out5);
            out6 = mad((half8)in6.s2, wei, out6);
            out7 = mad((half8)in7.s2, wei, out7);
        }
        {
            UCHAR4_TO_CHAR8(charWeights.scdef, scale);
            out0 = mad((half8)in0.s3, wei, out0);
            out1 = mad((half8)in1.s3, wei, out1);
            out2 = mad((half8)in2.s3, wei, out2);
            out3 = mad((half8)in3.s3, wei, out3);
            out4 = mad((half8)in4.s3, wei, out4);
            out5 = mad((half8)in5.s3, wei, out5);
            out6 = mad((half8)in6.s3, wei, out6);
            out7 = mad((half8)in7.s3, wei, out7);
        }
    }

    // reduction ë° ì¶œë ¥
    #if WI_K > 1
    sum0[LLID] = out0;
    sum1[LLID] = out1;
    sum2[LLID] = out2;
    sum3[LLID] = out3;
    sum4[LLID] = out4;
    sum5[LLID] = out5;
    sum6[LLID] = out6;
    sum7[LLID] = out7;
    barrier(CLK_LOCAL_MEM_FENCE);
    
    for (int i = WGS/2; i >= WGS/WI_K_SIZE; i /= 2) {
        if (LLID < i) {
            sum0[LLID] = sum0[LLID] + sum0[LLID + i];
            if (out_b_idx + 1 < N) sum1[LLID] = sum1[LLID] + sum1[LLID + i];
            if (out_b_idx + 2 < N) sum2[LLID] = sum2[LLID] + sum2[LLID + i];
            if (out_b_idx + 3 < N) sum3[LLID] = sum3[LLID] + sum3[LLID + i];
            if (out_b_idx + 4 < N) sum4[LLID] = sum4[LLID] + sum4[LLID + i];
            if (out_b_idx + 5 < N) sum5[LLID] = sum5[LLID] + sum5[LLID + i];
            if (out_b_idx + 6 < N) sum6[LLID] = sum6[LLID] + sum6[LLID + i];
            if (out_b_idx + 7 < N) sum7[LLID] = sum7[LLID] + sum7[LLID + i];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    
    if (WI_K_IDX == 0) {
        dst = (global float*)((global char*)dst) + output_offset;
        vstore8(convert_float8(sum0[LLID]), 0, dst);
        if (out_b_idx + 1 < N) vstore8(convert_float8(sum1[LLID]), 0, dst + M);
        if (out_b_idx + 2 < N) vstore8(convert_float8(sum2[LLID]), 0, dst + M * 2);
        if (out_b_idx + 3 < N) vstore8(convert_float8(sum3[LLID]), 0, dst + M * 3);
        if (out_b_idx + 4 < N) vstore8(convert_float8(sum4[LLID]), 0, dst + M * 4);
        if (out_b_idx + 5 < N) vstore8(convert_float8(sum5[LLID]), 0, dst + M * 5);
        if (out_b_idx + 6 < N) vstore8(convert_float8(sum6[LLID]), 0, dst + M * 6);
        if (out_b_idx + 7 < N) vstore8(convert_float8(sum7[LLID]), 0, dst + M * 7);
    }
    #else
    dst = (global float*)((global char*)dst) + output_offset;
    vstore8(convert_float8(out0), 0, dst);
    if (out_b_idx + 1 < N) vstore8(convert_float8(out1), 0, dst + M);
    if (out_b_idx + 2 < N) vstore8(convert_float8(out2), 0, dst + M * 2);
    if (out_b_idx + 3 < N) vstore8(convert_float8(out3), 0, dst + M * 3);
    if (out_b_idx + 4 < N) vstore8(convert_float8(out4), 0, dst + M * 4);
    if (out_b_idx + 5 < N) vstore8(convert_float8(out5), 0, dst + M * 5);
    if (out_b_idx + 6 < N) vstore8(convert_float8(out6), 0, dst + M * 6);
    if (out_b_idx + 7 < N) vstore8(convert_float8(out7), 0, dst + M * 7);
    #endif
}
#endif
)";
}

#endif // SPLITK_GEMM_H
