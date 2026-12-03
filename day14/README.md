# Day 14: CUDA Libraries

## Objectives · Նպատակներ
- Օգտագործել cuRAND, cuBLAS և cuFFT, և իմանալ, թե երբ է գրադարանը գերադասելի սեփական kernel-ից
- Բացատրել FMA-ն և ինչու է մեկ հրամանով բազմապատկում-գումարումն ավելի ճշգրիտ
- Տարբերակել fp64, fp32, tf32, bf16 և fp16-ը՝ տիրույթով և mantissa-ով, և հասկանալ mixed precision-ը
- Բացատրել, թե ինչ է tensor core-ը և ինչ գործողություն է MMA-ն
- Բացատրել atomic-ներով float-երի կուտակման ոչ դետերմինիզմը և երբ է այն կարևոր
- Վերագրել warp-ի reduction-ը cooperative groups-ով և իմանալ, թե երբ է հասանելի ամբողջ grid-ի barrier-ը
- Ընդհանուր գծերով հասկանալ ռեկուրսիվ (dynamic parallelism) launch-երը
- Օգտագործել Thrust-ի կոնտեյներներն ու ալգորիթմները, և իմանալ, թե երբ է սեփական kernel-ը դեռ գերադասելի

## Key Concepts
- cuRAND (random generation)
- cuBLAS (linear algebra)
- cuFFT (FFT)
- Monte Carlo π estimation
- CUDA recursive kernel launch (dynamic parallelism)
- Cooperative groups: `tiled_partition`, group-typed shuffles, grid-wide sync

## Definitions · Սահմանումներ

*Terms introduced today. Same text as the matching entries in [GLOSSARY.md](../GLOSSARY.md).*

**Tensor Core** — SM-ի մասնագիտացված hardware միավոր խառը ճշգրտությամբ matrix multiply-accumulate-ի արագ կատարման համար։ Առկա է compute capability 7.0-ից սկսած։ Այն օգտագործում են cuBLAS-ը և cuDNN-ը, իսկ ուղիղ հասանելի է warp matrix ֆունկցիաներով։

**MMA (matrix multiply-accumulate)** — Tensor core-ի գործողությունը՝ `D = A * B + C` փոքր մատրիցային հատվածների վրա, որը warp-ը կատարում է մեկ հրամանով։ Հատվածների չափերը և հավասարեցումը ֆիքսված են hardware-ում, ուստի մատրիցների չափերը պետք է լինեն հատվածի չափի բազմապատիկ։

**fp64, fp32, tf32, bf16, fp16** — Լողացող կետով թվերի ձևաչափեր, որոնք տարբերվում են էքսպոնենտի և մանտիսի բիթերի քանակով. fp64՝ 11 և 52, fp32՝ 8 և 23, tf32՝ 8 և 10 (միայն tensor core-ի մուտքային ձևաչափ), bf16՝ 8 և 7 (նույն տիրույթը, ինչ fp32-ը, բայց ավելի ցածր ճշգրտությամբ), fp16՝ 5 և 10 (ավելի նեղ տիրույթ և ավելի ցածր ճշգրտություն, քան fp32-ը)։

**Խառը ճշգրտություն (mixed precision)** — Հաշվարկը կատարել նեղ ձևաչափով, իսկ կուտակումը՝ ավելի լայնով։ Սովորաբար մուտքերը fp16 կամ bf16 են, իսկ կուտակումը՝ fp32։ Tensor core-երն աշխատում են հենց այդպես։

**FMA (fused multiply-add)** — `a * b + c`-ի հաշվարկ մեկ կլորացմամբ՝ երկուսի փոխարեն։ Սա այն պատճառներից մեկն է, որոնց հետևանքով նույն մուտքերի և գործողությունների նույն հերթականության դեպքում GPU-ի և CPU-ի արդյունքները կարող են տարբերվել վերջին բիթերում։

**Atomic-ներով կուտակման ոչ դետերմինիզմ** — Atomic-ները չեն ամրագրում արժեքների գումարման հերթականությունը, իսկ լողացող կետով գումարումն ասոցիատիվ չէ։ Ուստի `atomicAdd`-ով float-եր կուտակող kernel-ը տարբեր գործարկումներում կարող է տարբեր արդյունք տալ։ Վերարտադրելի արդյունքի համար reduction-ի հերթականությունը պետք է ֆիքսված լինի։

**Ամբողջ grid-ի սինխրոնացում** — Barrier grid-ի բոլոր block-երի համար։ Այն հասանելի է cooperative groups-ով և միայն այն kernel-ների համար, որոնք գործարկված են `cudaLaunchCooperativeKernel`-ով, և որոնց բոլոր block-երը կարող են միաժամանակ resident լինել։

**`thrust::host_vector` և `thrust::device_vector`** — Thrust-ի երկու կոնտեյները, որոնք հիշողության տիրույթը ներառում են տիպի մեջ՝ առաջինը host-ի, երկրորդը՝ device-ի հիշողությունում։ Հատկացումն ու ազատումն ինքնաբերաբար են, իսկ մեկը մյուսին վերագրելը թաքնված `cudaMemcpy` է։

**Կատարման քաղաքականություն (execution policy)** — Thrust-ի ալգորիթմի առաջին արգումենտը, որը նշում է, թե որտեղ և ինչպես կատարվի գործողությունը՝ `thrust::host`, `thrust::device`, կամ `thrust::cuda::par.on(stream)`՝ կոնկրետ stream-ում։

**Fancy iterator** — Իտերատոր, որի հետևում իրական զանգված չկա. `counting_iterator`-ը արտադրում է `0, 1, 2, …`, `transform_iterator`-ը ֆունկցիա է կիրառում ընթերցման պահին, `zip_iterator`-ը մի քանի զանգված ներկայացնում է որպես tuple-ների մեկ հաջորդականություն։ Թույլ է տալիս խուսափել ժամանակավոր զանգվածներից։

**cuBLAS, cuFFT, cuRAND, cuDNN, NPP, nvJPEG, CUB, Thrust** — NVIDIA-ի գրադարաններ՝ համապատասխանաբար խիտ գծային հանրահաշվի, Ֆուրիեի արագ ձևափոխության, պատահական թվերի ստեղծման, deep learning-ի հիմնական գործողությունների, պատկերների և ազդանշանների մշակման, JPEG-ի վերծանման և կոդավորման, block-ի և device-ի մակարդակի զուգահեռ ալգորիթմների համար։ Thrust-ը STL-ի նման ալգորիթմների շերտ է CUB-ի վրա։

## Functions · Ֆունկցիաներ

*Interfaces introduced today. Full consolidated list in [API.md](../API.md); concepts in [GLOSSARY.md](../GLOSSARY.md).*

```c
// cuBLAS։ cublas_v2.h-ը այս անունները փոխարինում է _v2 տարբերակներով (cublasCreate_v2 և այլն)։ Նախատիպերը նույնն են
cublasStatus_t cublasCreate(cublasHandle_t *handle);
cublasStatus_t cublasDestroy(cublasHandle_t handle);

// CUBLAS_TF32_TENSOR_OP_MATH ռեժիմը թույլ է տալիս fp32 հաշվարկները կատարել tf32 tensor core-երով
cublasStatus_t cublasSetMathMode(cublasHandle_t handle, cublasMath_t mode);

// cuRAND device API՝ ամեն thread-ի սեփական վիճակը (curand_kernel.h)
__device__ void  curand_init(unsigned long long seed, unsigned long long sequence,
                             unsigned long long offset, curandState *state);
__device__ float curand_uniform(curandState *state);   // (0, 1]
__device__ float curand_normal(curandState *state);    // N(0, 1)
__device__ unsigned int curand(curandState *state);    // 32 պատահական բիթ

// cuRAND host API՝ device-ի զանգվածը լցնել մեկ կանչով (curand.h)
curandStatus_t curandCreateGenerator(curandGenerator_t *generator, curandRngType_t rng_type);
curandStatus_t curandSetPseudoRandomGeneratorSeed(curandGenerator_t generator,
                                                 unsigned long long seed);
curandStatus_t curandGenerateUniform(curandGenerator_t generator, float *outputPtr, size_t num);
curandStatus_t curandGenerateNormal(curandGenerator_t generator, float *outputPtr, size_t n,
                                    float mean, float stddev);
curandStatus_t curandDestroyGenerator(curandGenerator_t generator);

// Thrust՝ կոնտեյներներ և հում ցուցչի փոխակերպում
template <class T> class thrust::host_vector;
template <class T> class thrust::device_vector;
template <class T> T *thrust::raw_pointer_cast(thrust::device_ptr<T> p);
template <class T> thrust::device_ptr<T> thrust::device_pointer_cast(T *p);

// Thrust՝ ամենահաճախ օգտագործվող ալգորիթմները (առաջին արգումենտը՝ ըստ ցանկության, քաղաքականությունն է)
T    thrust::reduce(InputIt first, InputIt last, T init = T(), BinaryOp op = thrust::plus<T>());
void thrust::transform(InputIt first, InputIt last, OutputIt result, UnaryOp op);
T    thrust::transform_reduce(InputIt first, InputIt last, UnaryOp f, T init, BinaryOp op);
void thrust::inclusive_scan(InputIt first, InputIt last, OutputIt result);
void thrust::exclusive_scan(InputIt first, InputIt last, OutputIt result);
OutputIt thrust::copy_if(InputIt first, InputIt last, OutputIt result, Predicate pred);
void thrust::sort(RandomIt first, RandomIt last);
void thrust::sort_by_key(KeyIt kfirst, KeyIt klast, ValueIt vfirst);
Iterator thrust::max_element(ForwardIt first, ForwardIt last);

// C = alpha * op(A) * op(B) + beta * C։ Մատրիցները column-major են
cublasStatus_t cublasSgemm(cublasHandle_t handle, cublasOperation_t transa, cublasOperation_t transb,
                           int m, int n, int k,
                           const float *alpha, const float *A, int lda,
                           const float *B, int ldb,
                           const float *beta, float *C, int ldc);
cublasStatus_t cublasDgemm(cublasHandle_t handle, cublasOperation_t transa, cublasOperation_t transb,
                           int m, int n, int k,
                           const double *alpha, const double *A, int lda,
                           const double *B, int ldb,
                           const double *beta, double *C, int ldc);

// NPP։ Box ֆիլտր 8-բիթանոց մեկ ալիքով պատկերի համար՝ եզրերի մշակմամբ
NppStatus nppiFilterBoxBorder_8u_C1R(const Npp8u *pSrc, Npp32s nSrcStep, NppiSize oSrcSize,
                                     NppiPoint oSrcOffset, Npp8u *pDst, Npp32s nDstStep,
                                     NppiSize oSizeROI, NppiSize oMaskSize, NppiPoint oAnchor,
                                     NppiBorderType eBorderType);

// Kernel-ի cooperative launch։ Առանց դրա ամբողջ grid-ի սինխրոնացումը հնարավոր չէ
cudaError_t cudaLaunchCooperativeKernel(const void *func, dim3 gridDim, dim3 blockDim,
                                        void **args, size_t sharedMem, cudaStream_t stream);

// cooperative_groups։ g խումբը բաժանում է Size thread-անոց մասերի
template <unsigned int Size, typename ParentT>
thread_block_tile<Size, ParentT> tiled_partition(const ParentT &g);

// Օր 7-ի ֆունկցիաներ
int   __shfl_down_sync(unsigned mask, int var, unsigned int delta, int width = warpSize);
float atomicAdd(float *address, float val);
```

## Visual
![Monte Carlo pi estimation: random points scattered in a unit square, colored by whether they land inside or outside the inscribed quarter circle, with the pi ≈ 4 × inside/total formula](monte_carlo_pi.svg)

Each thread generates its own stream of random points with cuRAND, tests each one against the circle, and contributes its count toward a shared total — the same warp-reduction + atomicAdd pattern from Day 9, just applied to random sampling instead of image data.

## Cooperative Groups

The libraries above are one way to stop hand-writing primitives. Cooperative groups are the other: a typed wrapper over the warp-level intrinsics from Days 8 and 9 that ships with CUDA and makes the participation question structural instead of a comment you hope stays true.

Recall the Day 8 reduction. Every `__shfl_down_sync` takes a mask of participating lanes, and passing `0xFFFFFFFF` is a promise that all 32 lanes are live. Inside a bounds check or a divergent branch that promise is a lie, and since Volta — where lanes really can sit at different instructions — the result is undefined behaviour, not merely a wrong number. Nothing in the type system stops you.

```c++
#include <cooperative_groups.h>
namespace cg = cooperative_groups;

__device__ int warp_reduce(int val)
{
    auto tile = cg::tiled_partition<32>(cg::this_thread_block());
    for (int offset = tile.size() / 2; offset > 0; offset /= 2) {
        val += tile.shfl_down(val, offset);   // mask derived from `tile`, not asserted
    }
    return val;                                // every lane holds the sum
}
```

`tile` *is* the set of participating threads, so the mask can't disagree with reality. The same object gives you `tile.shfl()`, `tile.any()`, `tile.all()`, `tile.ballot()` and `tile.sync()` — one-for-one with the intrinsics in [INTRINSICS.md](../INTRINSICS.md), minus the footgun.

Three things it buys beyond safety:

- **Sizes other than 32.** `cg::tiled_partition<8>(block)` gives four independent 8-thread groups per warp, each reducing separately. Writing that with raw shuffles means hand-computing masks.
- **Group granularity as a parameter.** A reduction written against `cg::thread_group` works on a tile, a block, or a grid without changing the body.
- **Grid-wide sync.** `cg::this_grid().sync()` is a barrier across *every* block — the thing `__syncthreads()` explicitly cannot do. It's the only way to do a multi-phase algorithm without returning to the host between phases. The catch: the kernel must be launched with `cudaLaunchCooperativeKernel`, and the grid must be small enough that all blocks are co-resident (query it with `cudaOccupancyMaxActiveBlocksPerMultiprocessor` — see Day 2), so it's a real constraint, not free.

Why this sits on the library day: it's the same trade as reaching for cuBLAS instead of writing your own GEMM. Someone else already got the edge cases right, the abstraction costs nothing at runtime (it compiles to the same SASS), and the version you'd write by hand is the version with the subtle mask bug. Tasks 91 and 97 in [TASKS.md](../TASKS.md) are the on-ramp.

## cuRAND

Երկու տարբեր API կա, և ընտրությունը որոշվում է նրանով, թե պատահական թվերը որտեղ են պետք։

### Device API՝ ամեն thread-ն ինքն է գեներացնում

Պետք է, երբ թվերը օգտագործվում են հենց kernel-ի ներսում և առանձին զանգվածում պահելն անիմաստ է (Monte Carlo-ն հենց այդպիսին է)։ Ամեն thread ունի **իր** վիճակը՝ `curandState`։

```c++
#include <curand_kernel.h>

__global__ void setup_rng(curandState *states, unsigned long long seed, int n)
{
    int id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id < n) {
        curand_init(seed, id, 0, &states[id]);   // seed, sequence, offset, state
    }
}

__global__ void use_rng(curandState *states, float *out, int n)
{
    int id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= n) return;

    curandState local = states[id];              // ռեգիստր՝ ոչ թե global ամեն կանչին
    float x = curand_uniform(&local);            // (0, 1]
    float y = curand_normal(&local);             // N(0, 1)
    unsigned int k = curand(&local);             // 32 բիթ
    out[id] = x + y;
    states[id] = local;                          // հետ գրել, որ հաջորդ launch-ը շարունակի
}
```

Չորս բան, որ որոշում են՝ ճիշտ կաշխատի, թե ոչ.

- **Նույն `seed`, տարբեր `sequence`։** `curand_init(seed, id, 0, …)`-ում երկրորդ արգումենտը thread-ի համարն է, և հենց դա է երաշխավորում, որ հաջորդականությունները չհատվեն։ Ամեն thread-ին **տարբեր seed** տալը տարածված սխալ է. այդ դեպքում հաջորդականությունները կարող են փոխկապակցված լինել։
- **`curand_init`-ը թանկ է։** Այն կատարում է skip-ahead՝ հաջորդականությունը `sequence`-ով առաջ տանելու համար։ Դրա համար է այն առանձին kernel-ում և մեկ անգամ, ոչ թե ամեն օգտագործման ժամանակ։
- **Վիճակը պատճենել ռեգիստր։** `curandState`-ը մի քանի տասնյակ բայթ է. ամեն `curand_uniform(&states[id])` կանչը global memory-ի ընթերցում և գրառում է։ Տեղային պատճենը և վերջում մեկ գրառումը էական տարբերություն են տալիս։
- **Հետ գրելը պարտադիր է**, եթե նույն վիճակները օգտագործվելու են հաջորդ launch-ում։ Հակառակ դեպքում ամեն launch կսկսի նույն տեղից և կտա նույն թվերը։

### Host API՝ մեկ կանչով լցնել զանգվածը

Պետք է, երբ պարզապես հարկավոր է պատահական թվերի մեծ զանգված device-ի վրա։ Այստեղ `curandState` ընդհանրապես չկա։

```c++
#include <curand.h>

curandGenerator_t gen;
curandCreateGenerator(&gen, CURAND_RNG_PSEUDO_DEFAULT);
curandSetPseudoRandomGeneratorSeed(gen, 1234ULL);

float *d_data;
cudaMalloc(&d_data, n * sizeof(float));
curandGenerateUniform(gen, d_data, n);          // լցնում է device-ի հիշողությունը
// … օգտագործել d_data-ն …
curandDestroyGenerator(gen);
```

Կոմպիլյացիան երկու դեպքում էլ պահանջում է `-lcurand`։

**Ո՞րն ընտրել։** Եթե թիվը կարդացվում է ճիշտ մեկ անգամ և անմիջապես օգտագործվում, device API-ն խնայում է ամբողջ զանգվածը՝ և՛ հիշողությունը, և՛ դրա վրայով անցումը։ Եթե նույն պատահական տվյալները պետք են մի քանի անգամ կամ մի քանի kernel-ի համար, host API-ն ավելի պարզ է։

## Thrust

Thrust-ը STL-ի նման շերտ է CUB-ի վրա։ Header-only է, գալիս է CUDA toolkit-ի հետ (CCCL-ի մաս), լրացուցիչ linking չի պահանջում. բավական է ֆայլը կոմպիլյացիա անել `nvcc`-ով։ Նրա արժեքն այն է, որ այս կուրսի կեսը՝ reduction, scan, տարրերի հավաքում, տեսակավորում, դառնում է մեկ տող։

### Հիշողության մոդելը

Thrust-ում հիշողության տիրույթը մտնում է **տիպի մեջ**, ոչ թե որոշվում է գործարկման ժամանակ.

```c++
#include <thrust/host_vector.h>
#include <thrust/device_vector.h>

thrust::host_vector<float>   h(1000, 1.0f);   // host-ի հիշողությունում, ինչպես std::vector
thrust::device_vector<float> d = h;           // հատկացում + cudaMemcpy՝ ինքնաբերաբար
h = d;                                        // հետ՝ device → host
```                                           // երկուսն էլ ազատվում են ինքնաբերաբար

Երեք բան, որ պետք է իմանալ.

- **Վերագրումը պատճենում է։** `d = h` տողը թաքնված `cudaMemcpy` է։ Այն երևում է profiler-ում, բայց ոչ կոդում — հեշտ է պատահաբար պատճենել ցիկլի ներսում։
- **`d[i]`-ն host-ից աշխատում է, բայց սարսափելի դանդաղ է։** Ամեն այդպիսի դիմում առանձին `cudaMemcpy` է՝ մեկ տարրի համար։ Ցիկլում գրելը ամենահաճախ հանդիպող սխալն է։
- **Սեփական kernel-ին փոխանցելու համար պետք է հում ցուցիչ.**
  ```c++
  float *p = thrust::raw_pointer_cast(d.data());
  my_kernel<<<blocks, threads>>>(p, d.size());
  ```

Իսկ հակառակ ուղղությամբ՝ արդեն `cudaMalloc`-ով հատկացված հիշողության վրա Thrust-ի ալգորիթմ կիրառելու համար կա `thrust::device_ptr<T>`։

### Ալգորիթմները, որոնք արդեն գրված են

| Խումբ | Ֆունկցիաներ |
|---|---|
| Ձևափոխում | `transform`, `for_each`, `fill`, `sequence`, `generate` |
| Reduction | `reduce`, `transform_reduce`, `inner_product`, `count`, `count_if`, `min_element`, `max_element`, `minmax_element` |
| Scan | `inclusive_scan`, `exclusive_scan`, `transform_inclusive_scan` |
| Հավաքում և ֆիլտրում | `copy_if`, `remove_if`, `partition`, `unique` |
| Տեսակավորում | `sort`, `stable_sort`, `sort_by_key` |
| Որոնում | `find`, `find_if`, `binary_search`, `lower_bound`, `upper_bound` |
| Հատվածային | `reduce_by_key`, `inclusive_scan_by_key` |

Օրինակ՝ Օր 8-ի առաջին երեք առաջադրանքը.

```c++
float sum  = thrust::reduce(d.begin(), d.end());                      // գումար
auto   mx  = thrust::max_element(d.begin(), d.end());                 // առավելագույնը
thrust::inclusive_scan(d.begin(), d.end(), out.begin());              // scan
auto   end = thrust::copy_if(d.begin(), d.end(), out.begin(), pred);  // հավաքում
```

### Fancy iterator-ներ

Thrust-ի ամենաօգտակար մասը ոչ թե ալգորիթմներն են, այլ իտերատորները, որոնք թույլ են տալիս **խուսափել ժամանակավոր զանգվածներից**.

- `counting_iterator` — վիրտուալ `0, 1, 2, …` հաջորդականություն, առանց հիշողության
- `constant_iterator` — կրկնվող արժեք
- `transform_iterator` — ֆունկցիա կիրառում է ընթերցման պահին
- `zip_iterator` — մի քանի զանգված մեկ tuple-ի հաջորդականության պես
- `permutation_iterator` — ընթերցում է ըստ ինդեքսների զանգվածի

```c++
// x[i]*x[i]-ների գումարը՝ առանց քառակուսիների համար առանձին զանգված հատկացնելու
float ss = thrust::transform_reduce(d.begin(), d.end(),
                                    thrust::square<float>(), 0.0f, thrust::plus<float>());
```

### Կատարման քաղաքականությունը և stream-երը

Լռելյայն Thrust-ի ալգորիթմները **սինխրոն** են. `thrust::reduce`-ը արժեք է վերադարձնում, ուրեմն սպասում է։ Կոնկրետ stream-ում տեղադրելու համար.

```c++
#include <thrust/execution_policy.h>
thrust::transform(thrust::cuda::par.on(stream), d.begin(), d.end(), out.begin(), f);
```

Կան նաև `thrust::device` և `thrust::host` քաղաքականությունները՝ տիրույթը բացահայտ նշելու համար։

**Ուշադրություն ժամանակավոր հիշողությանը։** `sort`-ի և `reduce_by_key`-ի պես ալգորիթմները ներսում հիշողություն են հատկացնում։ Ցիկլում դա նշանակում է հատկացում ամեն կրկնությունում — Օր 15-ի խնդիրը, և լուծումը նույնն է՝ սեփական allocator կամ pool։

**Ե՞րբ գրել ձեռքով։** Երբ գործողությունը պետք է **միաձուլվի** հարևանի հետ՝ գլոբալ հիշողության մի անցում խնայելու համար։ Thrust-ի ամեն կանչ առանձին անցում է տվյալների վրայով. երեք հաջորդական `transform` նշանակում է երեք անցում, իսկ ձեռքով գրված մեկ kernel-ը՝ մեկ։ Fancy iterator-ները այդ խնդիրը մասամբ լուծում են, բայց ոչ միշտ։

## Hands-On Task
Estimate π using Monte Carlo sampling with cuRAND. Monte Carlo estimation is genuinely a pure-math task, not an image one — but [`template.cu`](template.cu) adds a bonus second part: fill a real `cv::cuda::GpuMat` with cuRAND-generated noise and display it, so today still touches `GpuMat` even though the core exercise doesn't need it.

## Self-Learning
1. Use cuRAND to generate uniform random points in `[0,1)^2` and estimate π via the classic Monte Carlo circle/square ratio.
2. Use cuBLAS to perform a matrix-vector multiply and compare against your Day 10 matrix multiplication kernel.
3. Use cuFFT to compute the FFT of a signal and compare against your Day 8 32-point FFT attempt.
4. (Stretch) Try a recursive/dynamic-parallelism kernel launch — have a kernel launch a child kernel.
5. Fill in `fill_noise_image` in [`template.cu`](template.cu) and display the result with `cv::imshow`.
6. Rewrite your Day 8 `warp_reduce_sum` using `cg::tiled_partition<32>` and confirm it produces the same answer. Then change the tile size to 8 and reason about what the four partial sums now represent.
7. (Stretch) Use `cg::this_grid().sync()` to do a two-phase reduction in a single kernel launch — no host round-trip between phases. You'll need `cudaLaunchCooperativeKernel` and a grid small enough for all blocks to be co-resident.

## Self-Check
No answers given — these are for you to reason through, or discuss with a classmate/instructor.

1. Why does each thread need its own `curandState` instead of every thread sharing one?
2. Why does the Monte Carlo pi estimate get more accurate with more samples but (in principle) never land on exactly π?
3. Why do GPUs older than Volta have zero tensor cores, and what does that mean for cuBLAS performance on them?
4. `cg::tiled_partition<32>(block)` and a raw `__shfl_down_sync(0xFFFFFFFF, ...)` compile to the same instruction. So what exactly does the cooperative-groups version prevent?
5. `__syncthreads()` synchronizes a block; `cg::this_grid().sync()` synchronizes the whole grid. Why does the second one require a special launch API and a limit on grid size, when the first doesn't?

## Code Template
See [`template.cu`](template.cu) for a skeleton to start from.

No CUDA GPU on your machine? Run this lab in the [course Colab notebook](https://colab.research.google.com/drive/1zDtYkz8WwD7sOIucSyUoxm2n7RYWJxVZ?usp=sharing) instead — free T4, compute capability 7.5, which is exactly the `-arch=sm_75` the template compiles for. One caveat for this day: Colab's preinstalled OpenCV is CPU-only, so `cv::cuda::GpuMat` will not link. Either build OpenCV with `-DWITH_CUDA=ON` in the notebook, or swap the image I/O for a `cudaMalloc` buffer and a synthetic image — the CUDA content of this day is unchanged either way. Full setup in the [root README](../README.md#-no-cuda-gpu-start-here).
