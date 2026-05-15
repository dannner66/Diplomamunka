#include "cuda_runtime.h"
#include "device_launch_parameters.h"
#include <stdio.h>
//#include <Windows.h>
#include <ctime>

//d THREADS >= 512 required the code will load up the S9S[512] table in the shared memory with 
#define THREADS				256    // This value should not be less than 512 because at the beginning of each kernel, 512 threads copy one value of 9x9 S-box form the global memory to the shared memory
//d keep the threads count: 1024*2048 = 512*4096 = 2^21
#define BLOCKS				8192

//d unused variables
long long trial = 1, keys = 10;   double PCFreq = 0.0;    long long CounterStart = 0;

//d just for shortcut
#define bit8 unsigned char
#define bit16 unsigned short int
#define bit32 unsigned int
#define bit64 unsigned long long 

// S-boxes of KASUMI
//d uses two separate S-boxes in the FI component because it splits the 16-bit input into 9+7 bits and applies separate permutations of different sizes to each part 

//d 7->8bit; 9->16bit stored in Sboxes in CPU RAM / Host memory
//d This will later be copied to the unified memory
bit8 S7[128] = {   54, 50, 62, 56, 22, 34, 94, 96, 38,  6, 63, 93,  2, 18,123, 33,   55,113, 39,114, 21, 67, 65, 12, 47, 73, 46, 27, 25,111,124, 81,   53,  9,121, 79, 52, 60, 58, 48,101,127, 40,120,104, 70, 71, 43,   20,122, 72, 61, 23,109, 13,100, 77,  1, 16,  7, 82, 10,105, 98,  117,116, 76, 11, 89,106,  0,125,118, 99, 86, 69, 30, 57,126, 87,  112, 51, 17,  5, 95, 14, 90, 84, 91,  8, 35,103, 32, 97, 28, 66,  102, 31, 26, 45, 75,  4, 85, 92, 37, 74, 80, 49, 68, 29,115, 44,   64,107,108, 24,110, 83, 36, 78, 42, 19, 15, 41, 88,119, 59,  3};
bit16 S9[512] = {  167,239,161,379,391,334,  9,338, 38,226, 48,358,452,385, 90,397,  183,253,147,331,415,340, 51,362,306,500,262, 82,216,159,356,177,  175,241,489, 37,206, 17,  0,333, 44,254,378, 58,143,220, 81,400,   95,  3,315,245, 54,235,218,405,472,264,172,494,371,290,399, 76,  165,197,395,121,257,480,423,212,240, 28,462,176,406,507,288,223,  501,407,249,265, 89,186,221,428,164, 74,440,196,458,421,350,163,  232,158,134,354, 13,250,491,142,191, 69,193,425,152,227,366,135,  344,300,276,242,437,320,113,278, 11,243, 87,317, 36, 93,496, 27,  487,446,482, 41, 68,156,457,131,326,403,339, 20, 39,115,442,124,  475,384,508, 53,112,170,479,151,126,169, 73,268,279,321,168,364,  363,292, 46,499,393,327,324, 24,456,267,157,460,488,426,309,229,  439,506,208,271,349,401,434,236, 16,209,359, 52, 56,120,199,277,  465,416,252,287,246,  6, 83,305,420,345,153,502, 65, 61,244,282,  173,222,418, 67,386,368,261,101,476,291,195,430, 49, 79,166,330,  280,383,373,128,382,408,155,495,367,388,274,107,459,417, 62,454,  132,225,203,316,234, 14,301, 91,503,286,424,211,347,307,140,374,   35,103,125,427, 19,214,453,146,498,314,444,230,256,329,198,285,   50,116, 78,410, 10,205,510,171,231, 45,139,467, 29, 86,505, 32,   72, 26,342,150,313,490,431,238,411,325,149,473, 40,119,174,355, 185,233,389, 71,448,273,372, 55,110,178,322, 12,469,392,369,190,   1,109,375,137,181, 88, 75,308,260,484, 98,272,370,275,412,111, 336,318,  4,504,492,259,304, 77,337,435, 21,357,303,332,483, 18,  47, 85, 25,497,474,289,100,269,296,478,270,106, 31,104,433, 84,  414,486,394, 96, 99,154,511,148,413,361,409,255,162,215,302,201,  266,351,343,144,441,365,108,298,251, 34,182,509,138,210,335,133,  311,352,328,141,396,346,123,319,450,281,429,228,443,481, 92,404,  485,422,248,297, 23,213,130,466, 22,217,283, 70,294,360,419,127,  312,377,  7,468,194,  2,117,295,463,258,224,447,247,187, 80,398,  284,353,105,390,299,471,470,184, 57,200,348, 63,204,188, 33,451,   97, 30,310,219, 94,160,129,493, 64,179,263,102,189,207,114,402,  438,477,387,122,192, 42,381,  5,145,118,180,449,293,323,136,380,   43, 66, 60,455,341,445,202,432,  8,237, 15,376,436,464, 59,461};

//d 32bit right rotation, not arithmetic right shift
//d The n bits falling off the right edge are not lost but return from the left. Bijective
__device__ bit32 arithmeticRightShift(bit32 x, bit32 n) { return (x >> n) | (x << (-n & 31)); }

//d 16bit left rotation: host version
bit16 LeftShift(bit16 x, bit16 n) { return (x << n) | (x >> (-n & 15)); }
//d 16bit left rotation: device version
__device__ bit16 LeftShiftd(bit16 x, bit16 n) { return (x << n) | (x >> (-n & 15)); }


//d shared: 
// - Each block gets its own copy
// - only threads in the block can see it
// - it disappears when the block finishes running

//d GPU, shared memory within block
//d The S7 S-Box is copied 1/block for the fast threads read 
//d first 128 threads
__shared__ bit8 S7S[128];

//d GPU, shared memory within block
//d The S9 S-Box is copied 1/block for the fast threads read
//d first 512 threads
__shared__ bit16 S9S[512];

//d GPU, shared memory, 8 16bit constant blocks
//d first 8 threads
__shared__ bit16 constants[8];

//d CPU/Host side static array with 8 KASUMI constants
bit16 constant[8] ={ 0x0123, 0x4567, 0x89AB,0xCDEF, 0xFEDC, 0xBA98, 0x7654, 0x3210};

//d FI component: non-linear 16->16-bit subfunction of the KASUMI algorithm, which is called within the FO round function (the FO calls FI three times with separate key fragments)
//d bijective with fix key in the 16 bits space
__device__ bit16 FId(bit16 input, bit16 roundkey) {
    //d input split: 16 -> 9+7 bits
    bit16 left, right, round_key_1, round_key_2, tmp_l, tmp_r;
    left = input >> 7; //d upper 9 bits
    right = input & 0b1111111; //d lower 7 bits
    //d key split: 16 -> 7+9 bits
    round_key_1 = roundkey >> 9; //d upper 7 bits
    round_key_2 = roundkey & 0b111111111; //d lower 9 bits
    //d save the right and use it as the S7's index
    
    //d first half
    
    tmp_l = right;
    //d S9(upper 9 bits) XOR right (lower 7 bits)
    //d     S9(upper 9 bits) -> 9 bit
    //d     right get +2 bit because of the XOR (+00 upper bits)
    tmp_r = S9S[left] ^ right;
    //d 9 bits result XOR rk2 -> 9 bits
    left = tmp_r ^ round_key_2;
    //d S7S[tmp_l] XOR (tmp_r mod 2^7) XOR rk1
    //d     S7S[tmp_l]: 7 bits
    //d     (tmp_r mod 2^7): tmp_r lower 7 bits because of S7 (S7 can only work with 7 bit long input)
    //d     rk1: 7 bits
    right = S7S[tmp_l] ^ (tmp_r & 0b1111111) ^ round_key_1; // ->7 bits
    //d left=9bits, right=7bits


    //d second half

    //d S9S[left] XOR right (lower 7 bits)
    tmp_l = right; // 7 bits
    //d S9S[left] XOR right again 9 bits
    tmp_r = S9S[left] ^ right;
    //d S7S[tmp_l] XOR (tmp_r mod 2^7) -> 7 bits
    left = S7S[tmp_l] ^ (tmp_r & 0b1111111);
    //d left=7bits, tmp_r=9bits

    //d concatenate to 16 bits
    //d   (left << 9): left 7 bits -> 7 upper bits with 9 left shift
    //d   tmp_r: lower 9 bit   
    return (left << 9) | tmp_r;
}

//d Roundfunction: 
//d - Split: L, R 16-16 bit
//d - instead of F(R, key) the code uses FId(L^KOi, Kli) (a feature of MISTY / KASUMI), but it retains the essence of the Feistel scheme.
//d - Feistel scheme: we mix the current half with a nonlinear image (FI) generated from the other half and the key
//d   note: Feistel - the circular function does not need to be invertible, yet the entire circle is invertible, therefore decryption is possible.

//d Split the 32 bit into two 16 bits (in_left, in_right)
//d 3 consecutive "small Feistel" steps:
//d     out_right = FI(in_left XOR KO1, KI1) XOR in_right; then swap
//d     with similar KO2/KI2
//d     with similar KO3/KI3
//d At the end, concatenate ((out_left << 16) | out_right).
__device__ bit32 FOd(bit32 input, bit16 KO1, bit16 KO2, bit16 KO3, bit16 KI1, bit16 KI2, bit16 KI3) {
    bit16 in_left, in_right, out_left, out_right;
    in_left = input >> 16;
    in_right = input & 0xFFFF;
    out_left = in_right;
    out_right = FId(in_left ^ KO1, KI1) ^ in_right;
    in_left = out_right;
    in_right = FId(out_left ^ KO2, KI2) ^ out_right;
    out_left = in_right;
    out_right = FId(in_left ^ KO3, KI3) ^ in_right;
    return (out_left << 16) | out_right;
}

//d FL: 32->32-bit, key-dependent, invertible transformation that only uses bitwise operations
//d Two 16-bit halves, simple AND/OR + rotational mixing
//d In the 8-round Feistel structure of KASUMI, the rounds alternate the order of FO and FL (odd/even rounds).
__device__ bit32 FLd(bit32 input, bit16 KL1, bit16 KL2) {
    bit16 in_left, in_right, out_right, out_left;
    in_left = input >> 16;
    in_right = input & 0xFFFF;
    out_right = in_right ^ LeftShiftd(in_left & KL1, 1);
    out_left = in_left ^ LeftShiftd(out_right | KL2, 1);
    return (out_left << 16) | out_right;
}


__global__ void KASUMI64Exhaustive(bit32 left, bit32 right, bit32 cipher_left, bit32 cipher_right, bit8* S7G, bit16* S9G) {
    //d Block-level loading of S-boxes into shared memory  
    bit32 threadIndex = blockIdx.x * blockDim.x + threadIdx.x;
//    int warpThreadIndex = threadIdx.x & 31;
    //d threadIdx.x < 128: load the 128 elements of S7
    //d threadIdx.x < 512: load the 512 elements of S9 
    if (threadIdx.x < 256) {
    //dd S7: 128 elements, the first 128 threads are enough
        if (threadIdx.x < 128) {
            S7S[threadIdx.x] = S7G[threadIdx.x];
        }

        //dd S9: 512 elements -> fill it with 2 steps
        S9S[threadIdx.x] = S9G[threadIdx.x];
        S9S[threadIdx.x + 256] = S9G[threadIdx.x + 256];
    }
    __syncthreads();
    //d __syncthreads() guarantees that each thread will only proceed after the entire load has been completed.
    __syncthreads();
    //d Keyspace params
    bit32 in_left, in_right, temp;
    //d It creates two 16-bit key components from the thread id: k1, k2
    //d In the KASUMI-64 variant, k5=k1, k6=k2, k7=k3, k8=k4
    bit16 k1 = threadIndex/65536, k2 = threadIndex % 65536, k3 = 0, k4 = 0, k5 = k1, k6 = k2, k7 = 0, k8 = 0;
    bit16 KL1, KL2, KO1, KO2, KO3, KI1, KI2, KI3;
//#pragma unroll
    //d (i, j) go through sections k3/k4
    //d i go from 0 to 65536 -> it tries all 16bits values of k4/k8 and sets k4 = k8, k8++
    //d Total per thread: 2^16 key tests. Total in the grid: (BLOCKS*THREADS) * 2^16.
    for (int j = 0; j < 1; j++) {
        for (int i = 0; i < 65536; i++) {
            in_left = left; in_right = right;
            //d scheme in every rounds:
            //d 1. We calculate the partial keys for the round (KL*, KO*, KI* from k* and the fixed constants using rot/XOR)
            //d 2. We call FL and FO (in odd rounds FL->FO, in even rounds FO->FL)
            //d 3. Feistel step: temp ^= in_right; in_right = in_left; in_left = temp;


            // Round 1
            //d 1.
            KL1 = LeftShiftd(k1, 1);    KL2 = k3 ^ 0x89AB;
            KO1 = LeftShiftd(k2, 5);    KO2 = LeftShiftd(k6, 8);    KO3 = LeftShiftd(k7, 13);
            KI1 = k5 ^ 0xFEDC;    KI2 = k4 ^ 0xCDEF;    KI3 = k8 ^ 0x3210;
            //d 2.
            temp = FLd(in_left, KL1, KL2);
            temp = FOd(temp, KO1, KO2, KO3, KI1, KI2, KI3);
            //d 3.
            temp ^= in_right;    in_right = in_left;    in_left = temp;
            // Round 2
            KL1 = LeftShiftd(k2, 1);    KL2 = k4 ^ 0xCDEF;
            KO1 = LeftShiftd(k3, 5);    KO2 = LeftShiftd(k7, 8);    KO3 = LeftShiftd(k8, 13);
            KI1 = k6 ^ 0xBA98;    KI2 = k5 ^ 0xFEDC;    KI3 = k1 ^ 0x0123;
            temp = FOd(in_left, KO1, KO2, KO3, KI1, KI2, KI3);
            temp = FLd(temp, KL1, KL2);
            temp ^= in_right;    in_right = in_left;    in_left = temp;
            // Round 3
            KL1 = LeftShiftd(k3, 1);    KL2 = k5 ^ 0xFEDC;
            KO1 = LeftShiftd(k4, 5);    KO2 = LeftShiftd(k8, 8);    KO3 = LeftShiftd(k1, 13);
            KI1 = k7 ^ 0x7654;    KI2 = k6 ^ 0xBA98;    KI3 = k2 ^ 0x4567;
            temp = FLd(in_left, KL1, KL2);
            temp = FOd(temp, KO1, KO2, KO3, KI1, KI2, KI3);
            temp ^= in_right;    in_right = in_left;    in_left = temp;
            // Round 4
            KL1 = LeftShiftd(k4, 1);    KL2 = k6 ^ 0xBA98;
            KO1 = LeftShiftd(k5, 5);    KO2 = LeftShiftd(k1, 8);    KO3 = LeftShiftd(k2, 13);
            KI1 = k8 ^ 0x3210;    KI2 = k7 ^ 0x7654;    KI3 = k3 ^ 0x89AB;
            temp = FOd(in_left, KO1, KO2, KO3, KI1, KI2, KI3);
            temp = FLd(temp, KL1, KL2);
            temp ^= in_right;    in_right = in_left;    in_left = temp;
            // Round 5
            KL1 = LeftShiftd(k5, 1);    KL2 = k7 ^ 0x7654;
            KO1 = LeftShiftd(k6, 5);    KO2 = LeftShiftd(k2, 8);    KO3 = LeftShiftd(k3, 13);
            KI1 = k1 ^ 0x0123;    KI2 = k8 ^ 0x3210;    KI3 = k4 ^ 0xCDEF;
            temp = FLd(in_left, KL1, KL2);
            temp = FOd(temp, KO1, KO2, KO3, KI1, KI2, KI3);
            temp ^= in_right;    in_right = in_left;    in_left = temp;
            // Round 6
            KL1 = LeftShiftd(k6, 1);    KL2 = k8 ^ 0x3210;
            KO1 = LeftShiftd(k7, 5);    KO2 = LeftShiftd(k3, 8);    KO3 = LeftShiftd(k4, 13);
            KI1 = k2 ^ 0x4567;    KI2 = k1 ^ 0x0123;    KI3 = k5 ^ 0xFEDC;
            temp = FOd(in_left, KO1, KO2, KO3, KI1, KI2, KI3);
            temp = FLd(temp, KL1, KL2);
            temp ^= in_right;    in_right = in_left;    in_left = temp;
            // Round 7
            //d At the end of round 7, you will receive the right half (in the Feistel sense)
            //d This must match the target cipher_right.
            //d the code uses 32-bit halves, so this is a strong filter. If it does not match, round 8 is skipped -> saving a lot of calculations
            //d if it matches, round 8 is run and the left half is also checked. Only then is prinf executed
            //d threadIndex encodes the pair (k1,k2); i encodes the value k4/k8 (because for every i, k8++, k4=k8). 
            //d Due to the KASUMI-64 binding, you can restore the entire key from this (k3/k7 fixed).
            KL1 = LeftShiftd(k7, 1);    KL2 = k1 ^ 0x0123;
            KO1 = LeftShiftd(k8, 5);    KO2 = LeftShiftd(k4, 8);    KO3 = LeftShiftd(k5, 13);
            KI1 = k3 ^ 0x89AB;    KI2 = k2 ^ 0x4567;    KI3 = k6 ^ 0xBA98;
            temp = FLd(in_left, KL1, KL2);
            temp = FOd(temp, KO1, KO2, KO3, KI1, KI2, KI3);
            temp ^= in_right;
            if (temp == cipher_right) {
                in_right = in_left;    in_left = temp;
                // Round 8
                KL1 = LeftShiftd(k8, 1);    KL2 = k2 ^ 0x4567;
                KO1 = LeftShiftd(k1, 5);    KO2 = LeftShiftd(k5, 8);    KO3 = LeftShiftd(k6, 13);
                KI1 = k4 ^ 0xCDEF;    KI2 = k3 ^ 0x89AB;    KI3 = k7 ^ 0x7654;
                temp = FOd(in_left, KO1, KO2, KO3, KI1, KI2, KI3);
                temp = FLd(temp, KL1, KL2);
                temp ^= in_right; //   in_right = in_left;    in_left = temp;
                if (temp == cipher_left) printf("The secret key is %08x%08x\n", threadIndex, i);
            }
            k8++; k4 = k8;
        }
        k7++; k3 = k7;
        /*       KL1 = LeftShiftd(k8, 1);    KL2 = k2 ^ 0x4567;
        KO1 = LeftShiftd(k1, 5);    KO2 = LeftShiftd(k5, 8);    KO3 = LeftShiftd(k6, 13);
        KI1 = k4 ^ 0xCDEF;    KI2 = k3 ^ 0x89AB;    KI3 = k7 ^ 0x7654;
        temp = FOd(in_left, KO1, KO2, KO3, KI1, KI2, KI3);
        temp = FLd(temp, KL1, KL2);
        temp ^= in_right; //   in_right = in_left;    in_left = temp;
        //printf("%08x%08x\n", in_left, in_right);

        if (temp == cipher_left)
            if (in_left == cipher_right)
                printf("The secret key is %08x%08x\n", threadIndex, i);
        k8++; k4 = k8;*/
    }
}

//d TMTO: Time-Memory Trade-Off
//d Instead of exhaustively searching the entire key space 
// K, you prepare tables in advance with a lot of computational work, 
// which you can then quickly search through many copies later on at the cost of more memory.

//d Main difference compared to the Exhaustive kernel:
//d - There is no pre-checking after round 7
//d - This is slower, but deterministic
//d - You check the entire output at once
//d The Exhaustive version first looked only at the right half after round 7 and only calculated round 8 if there was a match.
__global__ void KASUMI64EncryptionTMTO(bit32 left, bit32 right, bit32 cipher_left, bit32 cipher_right, bit8* S7G, bit16* S9G) {
    //d Block-level loading of S-boxes into shared memory  
    bit32 threadIndex = blockIdx.x * blockDim.x + threadIdx.x;
    //    int warpThreadIndex = threadIdx.x & 31;
    //d same as earlier
    if (threadIdx.x < 256) {
    //dd S7: 128 elements, the first 128 threads are enough
        if (threadIdx.x < 128) {
            S7S[threadIdx.x] = S7G[threadIdx.x];
        }

        //dd S9: 512 elements -> fill it with 2 steps
        S9S[threadIdx.x] = S9G[threadIdx.x];
        S9S[threadIdx.x + 256] = S9G[threadIdx.x + 256];
    }
    //d After __syncthreads(), all threads in the block read from on-chip shared -> fast FI/FO.
    __syncthreads();
    //d different k1, k2 for each thread; i-cycle advances k4/k8
    bit32 in_left, in_right, temp;
    bit16 k1 = threadIndex / 65536, k2 = threadIndex % 65536, k3 = 0, k4 = 0, k5 = k1, k6 = k2, k7 = 0, k8 = 0;
    bit16 KL1, KL2, KO1, KO2, KO3, KI1, KI2, KI3;
    //#pragma unroll
    for (int j = 0; j < 1; j++) {
        for (int i = 0; i < 65536; i++) {
            in_left = left; in_right = right;
            // Round 1
            KL1 = LeftShiftd(k1, 1);    KL2 = k3 ^ 0x89AB;
            KO1 = LeftShiftd(k2, 5);    KO2 = LeftShiftd(k6, 8);    KO3 = LeftShiftd(k7, 13);
            KI1 = k5 ^ 0xFEDC;    KI2 = k4 ^ 0xCDEF;    KI3 = k8 ^ 0x3210;
            temp = FLd(in_left, KL1, KL2);
            temp = FOd(temp, KO1, KO2, KO3, KI1, KI2, KI3);
            temp ^= in_right;    in_right = in_left;    in_left = temp;
            // Round 2
            KL1 = LeftShiftd(k2, 1);    KL2 = k4 ^ 0xCDEF;
            KO1 = LeftShiftd(k3, 5);    KO2 = LeftShiftd(k7, 8);    KO3 = LeftShiftd(k8, 13);
            KI1 = k6 ^ 0xBA98;    KI2 = k5 ^ 0xFEDC;    KI3 = k1 ^ 0x0123;
            temp = FOd(in_left, KO1, KO2, KO3, KI1, KI2, KI3);
            temp = FLd(temp, KL1, KL2);
            temp ^= in_right;    in_right = in_left;    in_left = temp;
            // Round 3
            KL1 = LeftShiftd(k3, 1);    KL2 = k5 ^ 0xFEDC;
            KO1 = LeftShiftd(k4, 5);    KO2 = LeftShiftd(k8, 8);    KO3 = LeftShiftd(k1, 13);
            KI1 = k7 ^ 0x7654;    KI2 = k6 ^ 0xBA98;    KI3 = k2 ^ 0x4567;
            temp = FLd(in_left, KL1, KL2);
            temp = FOd(temp, KO1, KO2, KO3, KI1, KI2, KI3);
            temp ^= in_right;    in_right = in_left;    in_left = temp;
            // Round 4
            KL1 = LeftShiftd(k4, 1);    KL2 = k6 ^ 0xBA98;
            KO1 = LeftShiftd(k5, 5);    KO2 = LeftShiftd(k1, 8);    KO3 = LeftShiftd(k2, 13);
            KI1 = k8 ^ 0x3210;    KI2 = k7 ^ 0x7654;    KI3 = k3 ^ 0x89AB;
            temp = FOd(in_left, KO1, KO2, KO3, KI1, KI2, KI3);
            temp = FLd(temp, KL1, KL2);
            temp ^= in_right;    in_right = in_left;    in_left = temp;
            // Round 5
            KL1 = LeftShiftd(k5, 1);    KL2 = k7 ^ 0x7654;
            KO1 = LeftShiftd(k6, 5);    KO2 = LeftShiftd(k2, 8);    KO3 = LeftShiftd(k3, 13);
            KI1 = k1 ^ 0x0123;    KI2 = k8 ^ 0x3210;    KI3 = k4 ^ 0xCDEF;
            temp = FLd(in_left, KL1, KL2);
            temp = FOd(temp, KO1, KO2, KO3, KI1, KI2, KI3);
            temp ^= in_right;    in_right = in_left;    in_left = temp;
            // Round 6
            KL1 = LeftShiftd(k6, 1);    KL2 = k8 ^ 0x3210;
            KO1 = LeftShiftd(k7, 5);    KO2 = LeftShiftd(k3, 8);    KO3 = LeftShiftd(k4, 13);
            KI1 = k2 ^ 0x4567;    KI2 = k1 ^ 0x0123;    KI3 = k5 ^ 0xFEDC;
            temp = FOd(in_left, KO1, KO2, KO3, KI1, KI2, KI3);
            temp = FLd(temp, KL1, KL2);
            temp ^= in_right;    in_right = in_left;    in_left = temp;
            // Round 7
            KL1 = LeftShiftd(k7, 1);    KL2 = k1 ^ 0x0123;
            KO1 = LeftShiftd(k8, 5);    KO2 = LeftShiftd(k4, 8);    KO3 = LeftShiftd(k5, 13);
            KI1 = k3 ^ 0x89AB;    KI2 = k2 ^ 0x4567;    KI3 = k6 ^ 0xBA98;
            temp = FLd(in_left, KL1, KL2);
            temp = FOd(temp, KO1, KO2, KO3, KI1, KI2, KI3);
            temp ^= in_right;
 
                in_right = in_left;    in_left = temp;
                // Round 8
                //d in this kernel you always calculate the 8th round
                //d in the end you check both halfs:
                //d - temp = left half (result of the 8th round Feistel-XOR)
                //d - in_left = right (from the exchange after the 7th round)
                //d if both match the target ciphertext -> key output 
                KL1 = LeftShiftd(k8, 1);    KL2 = k2 ^ 0x4567;
                KO1 = LeftShiftd(k1, 5);    KO2 = LeftShiftd(k5, 8);    KO3 = LeftShiftd(k6, 13);
                KI1 = k4 ^ 0xCDEF;    KI2 = k3 ^ 0x89AB;    KI3 = k7 ^ 0x7654;
                temp = FOd(in_left, KO1, KO2, KO3, KI1, KI2, KI3);
                temp = FLd(temp, KL1, KL2);
                temp ^= in_right; //   in_right = in_left;    in_left = temp;
                if (temp == cipher_left && in_left ==cipher_right) printf("The secret key is %08x%08x\n", threadIndex, i);
            
            k8++; k4 = k8;
        }
        k7++; k3 = k7;
        /*       KL1 = LeftShiftd(k8, 1);    KL2 = k2 ^ 0x4567;
        KO1 = LeftShiftd(k1, 5);    KO2 = LeftShiftd(k5, 8);    KO3 = LeftShiftd(k6, 13);
        KI1 = k4 ^ 0xCDEF;    KI2 = k3 ^ 0x89AB;    KI3 = k7 ^ 0x7654;
        temp = FOd(in_left, KO1, KO2, KO3, KI1, KI2, KI3);
        temp = FLd(temp, KL1, KL2);
        temp ^= in_right; //   in_right = in_left;    in_left = temp;
        //printf("%08x%08x\n", in_left, in_right);

        if (temp == cipher_left)
            if (in_left == cipher_right)
                printf("The secret key is %08x%08x\n", threadIndex, i);
        k8++; k4 = k8;*/
    }
}


//d This method faster because:
//d - S-box shared -> fast FI/FO table lookups
//d - Constants in register -> no memory access to these during round key generation
//d - Pre-filtering after round 7-> only counts round 8 in probably good cases
//d - Unroll (j-cycle) -> less control overhead
//d Trade off: the register solution occupies more register -> occupancy may decrease slightly

//d Keyspace size in this setting
//d - Threads: Blocks * Threads = 2048 * 1024 = 2^21
//d - i loop: 2^16 value (k4/k8)
//d - j loop: 2^4 value (k3/k7) -> Total number of keys tried ~2^(21+16+4)=2^41 keys during one kernel run
//d - for a "real" full k3 space, j should be set to 0-65535 -> another 2^12 multiplier

// We used many techniques to optimize KASUMI on GPUs and we achieved the best performance when we keep the constants at registers.
// This best performance is achieved at our KASUMI64ExhaustiveConstantsRegister kernel where the input is the plaintext and the corresponding ciphertext.
// Each thread in the kernel encrypts the plaintext with a different key to check if the target ciphertext is observed. 
// The last round is rarely performed since half of the ciphertext is already obtained at round 7 and if it correct, than the last round encryption is performed.
// The remaining Exhaustive Key Search kernels are kept for interested users.
//dd __launch_bounds__(THREADS, 2): the compiler choose a register-allocation where there is at least 2 BLOKK / SM space without spilling.
__global__ __launch_bounds__(THREADS, 2) void KASUMI64ExhaustiveConstantsRegister(bit32 left, bit32 right, bit32 cipher_left, bit32 cipher_right, bit8* S7G, bit16* S9G) {
    //d same as earlier
    bit32 threadIndex = blockIdx.x * blockDim.x + threadIdx.x;
    if (threadIdx.x < 256) {
    //dd S7: 128 elements, the first 128 threads are enough
        if (threadIdx.x < 128) {
            S7S[threadIdx.x] = S7G[threadIdx.x];
        }

        //dd S9: 512 elements -> fill it with 2 steps
        S9S[threadIdx.x] = S9G[threadIdx.x];
        S9S[threadIdx.x + 256] = S9G[threadIdx.x + 256];
    }
    __syncthreads();

    //d in registers c1-c8: faster than shared/global (constants[8]) - this gives the "ConstantsRegister" part of the kernel name
    bit32 in_left, in_right, temp;
    bit16 k1 = threadIndex / 65536, k2 = threadIndex % 65536, k3 = 0, k4 = 0, k5 = k1, k6 = k2, k7 = 0, k8 = 0;
    bit16 KL1, KL2, KO1, KO2, KO3, KI1, KI2, KI3;
    bit16 c1 = 0x0123, c2 = 0x4567, c3 = 0x89AB, c4 = 0xCDEF, c5 = 0xFEDC, c6 = 0xBA98, c7 = 0x7654, c8 = 0x3210;
    // k1 and k2 are determined by threadIndex, so using 2^32 threads is a good choice for exhausting k1 and k2
    // k3 and k4 are tried by the following i and j loops
    // i is between [0,65535], meaning the code tries every value for k4 (2^16 trials)
    // j is between [0,15] for k3 so that the experiment end in reasonable time (2^4 trials). For a real attack it should be in [0,65535]
    // k5, k6, k7, and k8 are identically to k1, k2, k3, and k4 for KASUMI-64, respectively
    // Note that for the default values BLOCKS = 2048, THREADS = 1024, i<65536, j<16, this kernel tries 2^41 keys
//d the compiler can unroll the j loop -> less control overhead, often better performance
//dd #pragma unroll -> commented because of register requirements
    for (int j = 0; j < 16; j++) {
        for (int i = 0; i < 65536; i++) {
            in_left = left; in_right = right;
            // Round 1
            KL1 = LeftShiftd(k1, 1);    KL2 = k3 ^ c3;
            KO1 = LeftShiftd(k2, 5);    KO2 = LeftShiftd(k6, 8);    KO3 = LeftShiftd(k7, 13);
            KI1 = k5 ^ c5;    KI2 = k4 ^ c4;    KI3 = k8 ^ c8;
            temp = FLd(in_left, KL1, KL2);
            temp = FOd(temp, KO1, KO2, KO3, KI1, KI2, KI3);
            temp ^= in_right;    in_right = in_left;    in_left = temp;
            // Round 2
            KL1 = LeftShiftd(k2, 1);    KL2 = k4 ^ c4;
            KO1 = LeftShiftd(k3, 5);    KO2 = LeftShiftd(k7, 8);    KO3 = LeftShiftd(k8, 13);
            KI1 = k6 ^ c6;    KI2 = k5 ^ c5;    KI3 = k1 ^ c1;
            temp = FOd(in_left, KO1, KO2, KO3, KI1, KI2, KI3);
            temp = FLd(temp, KL1, KL2);
            temp ^= in_right;    in_right = in_left;    in_left = temp;
            // Round 3
            KL1 = LeftShiftd(k3, 1);    KL2 = k5 ^ c5;
            KO1 = LeftShiftd(k4, 5);    KO2 = LeftShiftd(k8, 8);    KO3 = LeftShiftd(k1, 13);
            KI1 = k7 ^ c7;    KI2 = k6 ^ c6;    KI3 = k2 ^ c2;
            temp = FLd(in_left, KL1, KL2);
            temp = FOd(temp, KO1, KO2, KO3, KI1, KI2, KI3);
            temp ^= in_right;    in_right = in_left;    in_left = temp;
            // Round 4
            KL1 = LeftShiftd(k4, 1);    KL2 = k6 ^ c6;
            KO1 = LeftShiftd(k5, 5);    KO2 = LeftShiftd(k1, 8);    KO3 = LeftShiftd(k2, 13);
            KI1 = k8 ^ c8;    KI2 = k7 ^ c7;    KI3 = k3 ^ c3;
            temp = FOd(in_left, KO1, KO2, KO3, KI1, KI2, KI3);
            temp = FLd(temp, KL1, KL2);
            temp ^= in_right;    in_right = in_left;    in_left = temp;
            // Round 5
            KL1 = LeftShiftd(k5, 1);    KL2 = k7 ^ c7;
            KO1 = LeftShiftd(k6, 5);    KO2 = LeftShiftd(k2, 8);    KO3 = LeftShiftd(k3, 13);
            KI1 = k1 ^ c1;    KI2 = k8 ^ c8;    KI3 = k4 ^ c4;
            temp = FLd(in_left, KL1, KL2);
            temp = FOd(temp, KO1, KO2, KO3, KI1, KI2, KI3);
            temp ^= in_right;    in_right = in_left;    in_left = temp;
            // Round 6
            KL1 = LeftShiftd(k6, 1);    KL2 = k8 ^ c8;
            KO1 = LeftShiftd(k7, 5);    KO2 = LeftShiftd(k3, 8);    KO3 = LeftShiftd(k4, 13);
            KI1 = k2 ^ c2;    KI2 = k1 ^ c1;    KI3 = k5 ^ c5;
            temp = FOd(in_left, KO1, KO2, KO3, KI1, KI2, KI3);
            temp = FLd(temp, KL1, KL2);
            temp ^= in_right;    in_right = in_left;    in_left = temp;
            // Round 7
            KL1 = LeftShiftd(k7, 1);    KL2 = k1 ^ c1;
            KO1 = LeftShiftd(k8, 5);    KO2 = LeftShiftd(k4, 8);    KO3 = LeftShiftd(k5, 13);
            KI1 = k3 ^ c3;    KI2 = k2 ^ c2;    KI3 = k6 ^ c6;
            temp = FLd(in_left, KL1, KL2);
            temp = FOd(temp, KO1, KO2, KO3, KI1, KI2, KI3);
            temp ^= in_right;
            if (temp == cipher_right) {
                in_right = in_left;    in_left = temp;
                // Round 8
                KL1 = LeftShiftd(k8, 1);    KL2 = k2 ^ c2;
                KO1 = LeftShiftd(k1, 5);    KO2 = LeftShiftd(k5, 8);    KO3 = LeftShiftd(k6, 13);
                KI1 = k4 ^ c4;    KI2 = k3 ^ c3;    KI3 = k7 ^ c7;
                temp = FOd(in_left, KO1, KO2, KO3, KI1, KI2, KI3);
                temp = FLd(temp, KL1, KL2);
                temp ^= in_right; //   in_right = in_left;    in_left = temp;
                if (temp == cipher_left) printf("The secret key is %08x%08x\n", threadIndex, i);
            }
            k8++; k4 = k8;
        }
    k7++; k3 = k7;
    }
}


//d Main difference compared to ExhaustiveConstantsRegister
//d - no pre-filtering, always calculates 8 rounds -> slower, but deterministic, which is required for TMTO
//d - Output to global memory


// KASUMI64ExhaustiveConstantsRegisterTMTO kernel is different than the KASUMI64ExhaustiveConstantsRegister kernel because it is used for the generation of Time-Memory-Trade-Off Attack Tables.
// It is slower than KASUMI64ExhaustiveConstantsRegister because the last round is always performed and the table values are stored in the global memory
//dd __launch_bounds__(THREADS, 2): the compiler choose a register-allocation where there is at least 2 BLOKK / SM space without spilling.
__global__ __launch_bounds__(THREADS, 2) void KASUMI64ExhaustiveConstantsRegisterTMTO(bit32 left, bit32 right, bit32 cipher_left, bit32 cipher_right, bit8* S7G, bit16* S9G, bit32 cipherl[], bit32 cipherr[]) {
    bit32 threadIndex = blockIdx.x * blockDim.x + threadIdx.x;
    //    int warpThreadIndex = threadIdx.x & 31;
    if (threadIdx.x < 256) {
    //dd S7: 128 elements, the first 128 threads are enough
        if (threadIdx.x < 128) {
            S7S[threadIdx.x] = S7G[threadIdx.x];
        }

        //dd S9: 512 elements -> fill it with 2 steps
        S9S[threadIdx.x] = S9G[threadIdx.x];
        S9S[threadIdx.x + 256] = S9G[threadIdx.x + 256];
    }
    __syncthreads();
    bit32 in_left, in_right, temp;
    bit16 k1 = threadIndex / 65536, k2 = threadIndex % 65536, k3 = 0, k4 = 0, k5 = k1, k6 = k2, k7 = 0, k8 = 0;
    bit16 KL1, KL2, KO1, KO2, KO3, KI1, KI2, KI3;
    bit16 c1 = 0x0123, c2 = 0x4567, c3 = 0x89AB, c4 = 0xCDEF, c5 = 0xFEDC, c6 = 0xBA98, c7 = 0x7654, c8 = 0x3210;

//dd #pragma unroll -> ugyan azért
    for (int j = 0; j < 16; j++) {
        for (int i = 0; i < 65536; i++) {
            in_left = left; in_right = right;
            // Round 1
            KL1 = LeftShiftd(k1, 1);    KL2 = k3 ^ c3;
            KO1 = LeftShiftd(k2, 5);    KO2 = LeftShiftd(k6, 8);    KO3 = LeftShiftd(k7, 13);
            KI1 = k5 ^ c5;    KI2 = k4 ^ c4;    KI3 = k8 ^ c8;
            temp = FLd(in_left, KL1, KL2);
            temp = FOd(temp, KO1, KO2, KO3, KI1, KI2, KI3);
            temp ^= in_right;    in_right = in_left;    in_left = temp;
            // Round 2
            KL1 = LeftShiftd(k2, 1);    KL2 = k4 ^ c4;
            KO1 = LeftShiftd(k3, 5);    KO2 = LeftShiftd(k7, 8);    KO3 = LeftShiftd(k8, 13);
            KI1 = k6 ^ c6;    KI2 = k5 ^ c5;    KI3 = k1 ^ c1;
            temp = FOd(in_left, KO1, KO2, KO3, KI1, KI2, KI3);
            temp = FLd(temp, KL1, KL2);
            temp ^= in_right;    in_right = in_left;    in_left = temp;
            // Round 3
            KL1 = LeftShiftd(k3, 1);    KL2 = k5 ^ c5;
            KO1 = LeftShiftd(k4, 5);    KO2 = LeftShiftd(k8, 8);    KO3 = LeftShiftd(k1, 13);
            KI1 = k7 ^ c7;    KI2 = k6 ^ c6;    KI3 = k2 ^ c2;
            temp = FLd(in_left, KL1, KL2);
            temp = FOd(temp, KO1, KO2, KO3, KI1, KI2, KI3);
            temp ^= in_right;    in_right = in_left;    in_left = temp;
            // Round 4
            KL1 = LeftShiftd(k4, 1);    KL2 = k6 ^ c6;
            KO1 = LeftShiftd(k5, 5);    KO2 = LeftShiftd(k1, 8);    KO3 = LeftShiftd(k2, 13);
            KI1 = k8 ^ c8;    KI2 = k7 ^ c7;    KI3 = k3 ^ c3;
            temp = FOd(in_left, KO1, KO2, KO3, KI1, KI2, KI3);
            temp = FLd(temp, KL1, KL2);
            temp ^= in_right;    in_right = in_left;    in_left = temp;
            // Round 5
            KL1 = LeftShiftd(k5, 1);    KL2 = k7 ^ c7;
            KO1 = LeftShiftd(k6, 5);    KO2 = LeftShiftd(k2, 8);    KO3 = LeftShiftd(k3, 13);
            KI1 = k1 ^ c1;    KI2 = k8 ^ c8;    KI3 = k4 ^ c4;
            temp = FLd(in_left, KL1, KL2);
            temp = FOd(temp, KO1, KO2, KO3, KI1, KI2, KI3);
            temp ^= in_right;    in_right = in_left;    in_left = temp;
            // Round 6
            KL1 = LeftShiftd(k6, 1);    KL2 = k8 ^ c8;
            KO1 = LeftShiftd(k7, 5);    KO2 = LeftShiftd(k3, 8);    KO3 = LeftShiftd(k4, 13);
            KI1 = k2 ^ c2;    KI2 = k1 ^ c1;    KI3 = k5 ^ c5;
            temp = FOd(in_left, KO1, KO2, KO3, KI1, KI2, KI3);
            temp = FLd(temp, KL1, KL2);
            temp ^= in_right;    in_right = in_left;    in_left = temp;
            // Round 7
            KL1 = LeftShiftd(k7, 1);    KL2 = k1 ^ c1;
            KO1 = LeftShiftd(k8, 5);    KO2 = LeftShiftd(k4, 8);    KO3 = LeftShiftd(k5, 13);
            KI1 = k3 ^ c3;    KI2 = k2 ^ c2;    KI3 = k6 ^ c6;
            temp = FLd(in_left, KL1, KL2);
            temp = FOd(temp, KO1, KO2, KO3, KI1, KI2, KI3);
            temp ^= in_right;
            
                in_right = in_left;    in_left = temp;
                // Round 8
                KL1 = LeftShiftd(k8, 1);    KL2 = k2 ^ c2;
                KO1 = LeftShiftd(k1, 5);    KO2 = LeftShiftd(k5, 8);    KO3 = LeftShiftd(k6, 13);
                KI1 = k4 ^ c4;    KI2 = k3 ^ c3;    KI3 = k7 ^ c7;
                temp = FOd(in_left, KO1, KO2, KO3, KI1, KI2, KI3);
                temp = FLd(temp, KL1, KL2);
                temp ^= in_right; //   in_right = in_left;    in_left = temp;
 //               if (temp == cipher_left && in_left == cipher_right) printf("The secret key is %08x%08x\n", threadIndex, i);          
                cipherl[threadIndex] = temp; cipherr[threadIndex] = in_left; // In TMTO we will be writing the results to the memory, so we have this extra step
            k8++; k4 = k8;
        }
        k7++; k3 = k7;
        /*       KL1 = LeftShiftd(k8, 1);    KL2 = k2 ^ 0x4567;
        KO1 = LeftShiftd(k1, 5);    KO2 = LeftShiftd(k5, 8);    KO3 = LeftShiftd(k6, 13);
        KI1 = k4 ^ 0xCDEF;    KI2 = k3 ^ 0x89AB;    KI3 = k7 ^ 0x7654;
        temp = FOd(in_left, KO1, KO2, KO3, KI1, KI2, KI3);
        temp = FLd(temp, KL1, KL2);
        temp ^= in_right; //   in_right = in_left;    in_left = temp;
        //printf("%08x%08x\n", in_left, in_right);

        if (temp == cipher_left)
            if (in_left == cipher_right)
                printf("The secret key is %08x%08x\n", threadIndex, i);
        k8++; k4 = k8;*/
    }
}


//d it has the same 7-round pre-filtering as the register-based best version, 
//d but it keeps the round constants in shared memory (constants[8]) instead of registers. 
//d This makes it a little slower, but more flexible (the constants come as kernel parameters).
__global__ void KASUMI64ExhaustiveConstants(bit32 left, bit32 right, bit32 cipher_left, bit32 cipher_right, bit8* S7G, bit16* S9G, bit16* constantG) {
    bit32 threadIndex = blockIdx.x * blockDim.x + threadIdx.x;
    //    int warpThreadIndex = threadIdx.x & 31;
    if (threadIdx.x < 256) {
    //dd S7: 128 elements, the first 128 threads are enough
        if (threadIdx.x < 128) {
            S7S[threadIdx.x] = S7G[threadIdx.x];
        }

        //dd S9: 512 elements -> fill it with 2 steps
        S9S[threadIdx.x] = S9G[threadIdx.x];
        S9S[threadIdx.x + 256] = S9G[threadIdx.x + 256];
    }
    __syncthreads();
    bit32 in_left = left, in_right = right, temp;
    bit16 k1 = threadIndex / 65536, k2 = threadIndex % 65536, k3 = 0, k4 = 0, k5 = threadIndex / 65536, k6 = threadIndex % 65536, k7 = 0, k8 = 0;
    bit16 KL1, KL2, KO1, KO2, KO3, KI1, KI2, KI3;

#pragma unroll
    for (int j = 0; j < 16; j++) {
    for (int i = 0; i < 65536; i++) {
        in_left = left; in_right = right;
        // Round 1
        KL1 = LeftShiftd(k1, 1);    KL2 = k3 ^ constants[2];
        KO1 = LeftShiftd(k2, 5);    KO2 = LeftShiftd(k6, 8);    KO3 = LeftShiftd(k7, 13);
        KI1 = k5 ^ constants[4];    KI2 = k4 ^ constants[3];    KI3 = k8 ^ constants[7];
        temp = FLd(in_left, KL1, KL2);
        temp = FOd(temp, KO1, KO2, KO3, KI1, KI2, KI3);
        temp ^= in_right;    in_right = in_left;    in_left = temp;
        // Round 2
        KL1 = LeftShiftd(k2, 1);    KL2 = k4 ^ constants[3];
        KO1 = LeftShiftd(k3, 5);    KO2 = LeftShiftd(k7, 8);    KO3 = LeftShiftd(k8, 13);
        KI1 = k6 ^ constants[5];    KI2 = k5 ^ constants[4];    KI3 = k1 ^ constants[0];
        temp = FOd(in_left, KO1, KO2, KO3, KI1, KI2, KI3);
        temp = FLd(temp, KL1, KL2);
        temp ^= in_right;    in_right = in_left;    in_left = temp;
        // Round 3
        KL1 = LeftShiftd(k3, 1);    KL2 = k5 ^ constants[4];
        KO1 = LeftShiftd(k4, 5);    KO2 = LeftShiftd(k8, 8);    KO3 = LeftShiftd(k1, 13);
        KI1 = k7 ^ constants[6];    KI2 = k6 ^ constants[5];    KI3 = k2 ^ constants[1];
        temp = FLd(in_left, KL1, KL2);
        temp = FOd(temp, KO1, KO2, KO3, KI1, KI2, KI3);
        temp ^= in_right;    in_right = in_left;    in_left = temp;
        // Round 4
        KL1 = LeftShiftd(k4, 1);    KL2 = k6 ^ constants[5];
        KO1 = LeftShiftd(k5, 5);    KO2 = LeftShiftd(k1, 8);    KO3 = LeftShiftd(k2, 13);
        KI1 = k8 ^ constants[7];    KI2 = k7 ^ constants[6];    KI3 = k3 ^ constants[2];
        temp = FOd(in_left, KO1, KO2, KO3, KI1, KI2, KI3);
        temp = FLd(temp, KL1, KL2);
        temp ^= in_right;    in_right = in_left;    in_left = temp;
        // Round 5
        KL1 = LeftShiftd(k5, 1);    KL2 = k7 ^ constants[6];
        KO1 = LeftShiftd(k6, 5);    KO2 = LeftShiftd(k2, 8);    KO3 = LeftShiftd(k3, 13);
        KI1 = k1 ^ constants[0];    KI2 = k8 ^ constants[7];    KI3 = k4 ^ constants[3];
        temp = FLd(in_left, KL1, KL2);
        temp = FOd(temp, KO1, KO2, KO3, KI1, KI2, KI3);
        temp ^= in_right;    in_right = in_left;    in_left = temp;
        // Round 6
        KL1 = LeftShiftd(k6, 1);    KL2 = k8 ^ constants[7];
        KO1 = LeftShiftd(k7, 5);    KO2 = LeftShiftd(k3, 8);    KO3 = LeftShiftd(k4, 13);
        KI1 = k2 ^ constants[1];    KI2 = k1 ^ constants[0];    KI3 = k5 ^ constants[4];
        temp = FOd(in_left, KO1, KO2, KO3, KI1, KI2, KI3);
        temp = FLd(temp, KL1, KL2);
        temp ^= in_right;    in_right = in_left;    in_left = temp;
        // Round 7
        KL1 = LeftShiftd(k7, 1);    KL2 = k1 ^ constants[0];
        KO1 = LeftShiftd(k8, 5);    KO2 = LeftShiftd(k4, 8);    KO3 = LeftShiftd(k5, 13);
        KI1 = k3 ^ constants[2];    KI2 = k2 ^ constants[1];    KI3 = k6 ^ constants[5];
        temp = FLd(in_left, KL1, KL2);
        temp = FOd(temp, KO1, KO2, KO3, KI1, KI2, KI3);
        temp ^= in_right;
        if (temp == cipher_right) {
            in_right = in_left;    in_left = temp;
            // Round 8
            KL1 = LeftShiftd(k8, 1);    KL2 = k2 ^ constants[1];
            KO1 = LeftShiftd(k1, 5);    KO2 = LeftShiftd(k5, 8);    KO3 = LeftShiftd(k6, 13);
            KI1 = k4 ^ constants[3];    KI2 = k3 ^ constants[2];    KI3 = k7 ^ constants[6];
            temp = FOd(in_left, KO1, KO2, KO3, KI1, KI2, KI3);
            temp = FLd(temp, KL1, KL2);
            temp ^= in_right; //   in_right = in_left;    in_left = temp;
            if (temp == cipher_left) printf("The secret key is %08x%08x\n", threadIndex, i);
        }



 /*       // Round 8
        KL1 = LeftShiftd(k8, 1);    KL2 = k2 ^ constants[1];
        KO1 = LeftShiftd(k1, 5);    KO2 = LeftShiftd(k5, 8);    KO3 = LeftShiftd(k6, 13);
        KI1 = k4 ^ constants[3];    KI2 = k3 ^ constants[2];    KI3 = k7 ^ constants[6];
        temp = FOd(in_left, KO1, KO2, KO3, KI1, KI2, KI3);
        temp = FLd(temp, KL1, KL2);
        temp ^= in_right;    in_right = in_left;    in_left = temp;
        //printf("%08x%08x\n", in_left, in_right);

        if (in_left == cipher_left)
            if (in_right == cipher_right)
                printf("The secret key is %08x%08x\n", threadIndex, i);*/
        k8++; k4 = k8;
    }
    k7++; k3 = k7;
    }
}

int main(void) {
    //d it uses the 0 GPU
	cudaSetDevice(0);
    //d It set a 64-bit plaintext (L=0, R=0) and a target ciphertext (CL, CR).
    //d It passes these to the kernels 
    bit32 plaintextl = 0, plaintextr=0, ciphertextl= 0xf54cfbf7, ciphertextr= 0x5f3b5699;
    //d S7d, S9d, constantd: S-boxes and round constants for GPU
    // Allocate tables
    bit8 *S7d;
    bit16 *S9d;
    bit16* constantd;
    float milliseconds = 0;
    //d ciphertextl_d, ciphertextr_d: device (GPU) side output arrays 
    //d for the left/right half after round 8 (TMTO/benchmark).
    bit32* ciphertextl_d, *ciphertextr_d;
    //d cipherl, cipherr: host (CPU) side buffers where the device outputs are copied back
    bit32* cipherl, * cipherr;
    //d It occupies two CPU-side arrays (both with a size of number of threads = BLOCKS*THREADS).
    //d Here, each thread has one output slot.
    cipherl = (bit32*)calloc(BLOCKS * THREADS, sizeof(bit32));
    cipherr = (bit32*)calloc(BLOCKS * THREADS, sizeof(bit32));
    //d It reserves the same size GPU memory blocks for the outputs. 
    //d It writes here according to the kernel threadIndex.
    cudaMalloc((void**)&ciphertextl_d, BLOCKS * THREADS * sizeof(bit32));
    cudaMalloc((void**)&ciphertextr_d, BLOCKS * THREADS * sizeof(bit32));
    //d Unified Memory: S7d, S9d, constantd pointers are valid on both host and device
    //d The driver migrates the pages when the GPU first accesses them
    //d It copies the values from the static S7, S9, constant arrays into these UM buffers
    cudaMallocManaged(&S7d, 128 * sizeof(bit8));
    cudaMallocManaged(&constantd, 8 * sizeof(bit16));
    cudaMallocManaged(&S9d, 512 * sizeof(bit16));
    for (int i = 0; i < 128; i++) S7d[i] = S7[i];
    for (int i = 0; i < 512; i++) S9d[i] = S9[i];
    for (int i = 0; i < 8; i++) constantd[i] = constant[i];
    //d cudaDeviceSynchronize() ensures that all host-side copies and any UM migrations have been completed before timing the kernel launch
    //d 2 types of timing:
    //d - CUDA event: typically kernel runtime
    //d - CPU wall-clock: total phase time (kernel + memcopy + others)
    cudaDeviceSynchronize(); clock_t beginTime = clock();
    cudaEvent_t start, stop;	cudaEventCreate(&start);	cudaEventCreate(&stop);	cudaEventRecord(start);
    // comment the below CUDA kernel call and uncomment the next line for TMTO kernel
    //d the commented one is faster
    KASUMI64ExhaustiveConstantsRegister << <BLOCKS, THREADS >> > (plaintextl, plaintextr, ciphertextl, ciphertextr, S7d, S9d); // Kernel for exhaustive search benchmark
    //KASUMI64ExhaustiveConstantsRegisterTMTO << <BLOCKS, THREADS >> > (plaintextl, plaintextr, ciphertextl, ciphertextr, S7d, S9d, ciphertextl_d,ciphertextr_d); // Kernel for TMTO table creation benchmark
    //d kernel time
    cudaEventRecord(stop);	cudaEventSynchronize(stop);
    cudaEventElapsedTime(&milliseconds, start, stop);	printf("Time elapsed: %f milliseconds ", milliseconds);
    //d the contents of the two device output arrays are copied to the host buffer
    //d Each thread writes to its own index -> on the host, cipherl[idx] and cipherr[idx] are the output of the last key tried by that thread (because the kernel overwrites the same slot in every i/j round)
    //d This is sufficient for benchmarking / chaining purpoes. 
    cudaMemcpy(cipherl, ciphertextl_d, BLOCKS * THREADS * sizeof(bit32), cudaMemcpyDeviceToHost);
    cudaMemcpy(cipherr, ciphertextr_d, BLOCKS * THREADS * sizeof(bit32), cudaMemcpyDeviceToHost);
    cudaDeviceSynchronize();
    //d Full time (kernel+memcopy+event) + errorstate
    printf("Time elapsed: %f sec\n", float(clock() - beginTime) / CLOCKS_PER_SEC);
    printf("-------------------------------\n");
	printf("%s\n", cudaGetErrorString(cudaGetLastError()));
    //d cudaMemcpy: memorycopy between the CPU and GPU
    
    //d "optional"
    //d cudaEventDestroy(start);
    //d cudaEventDestroy(stop);
    //d cudaFree(ciphertextl_d);
    //d cudaFree(ciphertextr_d);
    //d cudaFree(S7d);
    //d cudaFree(S9d);
    //d cudaFree(constantd);
    //d free(cipherl);
    //d free(cipherr);
    //d cudaDeviceReset();
}