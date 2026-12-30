/* Independent scalar replay of the v4 templates, including the complete tape schedule.
 * Build with C11, no fast math and FP contraction disabled. Host-native binary files
 * are generated locally by reproduce.py. No accelerator, network or system state.
 */
#include <assert.h>
#include <float.h>
#include <inttypes.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

_Static_assert(FLT_RADIX == 2 && FLT_MANT_DIG == 24 && sizeof(float) == 4, "need binary32");
enum { HUB = 124, PORTS = 250, CAP = 12288 };
enum { SET, COPY, ADD, SUB, MUL, DIV, ABS, EQ, GT, SELECT };
enum { SETUP, SHAPE, LEARN, FIT, VOTE, BLOCKS };
typedef struct { int32_t op, d, a, b, c; } Instruction;
_Static_assert(sizeof(Instruction)==20, "need five int32 words per instruction");

static float hub[CAP], port[PORTS];
static int initialized[CAP], used[128][128], unit[CAP];
static int vars, image[81], label, result;
static int length[BLOCKS];
static Instruction *code[BLOCKS];
static uint64_t fj, cycles, recv_count, send_count;
static uint64_t work[BLOCKS+3], ticks[BLOCKS+3], transfer_fj, copy_local;

static int32_t i32(FILE *file) {
    int32_t a;
    if (fread(&a, sizeof(a), 1, file) != 1) abort();
    return a;
}

static void load_program(FILE *file) {
    vars = i32(file);
    assert(vars > 0 && vars < CAP);
    label = i32(file);
    result = i32(file);
    int selected = 0;
    for (int i=0; i<81; i++) {
        image[i] = i32(file);
        selected += image[i] >= 0;
    }
    assert(selected == 49);
    used[64][31] = 1; /* reserved local staging position on every port */
    for (int k=0; k<vars; k++) {
        int u = i32(file), v = i32(file);
        assert(u>=0 && u<128 && v>=0 && v<128 && !used[u][v]);
        assert(u<32 || u>95 || v<32 || v>95);
        used[u][v] = 1;
        int distance = abs(u-64) + abs(v-63);
        assert(distance>=32 && distance<=128);
        unit[k] = 2*distance;
    }
    for (int j=0; j<BLOCKS; j++) {
        length[j] = i32(file);
        assert(length[j]>0 && length[j]<1000000);
        code[j] = malloc(sizeof(Instruction)*length[j]);
        if (!code[j] || fread(code[j], sizeof(Instruction), length[j], file)!=(size_t)length[j])
            abort();
    }
    assert(fgetc(file)==EOF);
}

static float read_hub(int a) {
    assert(a>=0 && a<vars && initialized[a]);
    fj += unit[a];
    cycles++;
    return hub[a];
}

static void write_hub(int d, float x) {
    assert(d>=0 && d<vars && isfinite(x));
    fj += unit[d];
    cycles++;
    hub[d] = x;
    initialized[d] = 1;
}

static void execute(int section) {
    uint64_t start_fj = fj, start_ns = cycles;
    for (int j=0; j<length[section]; j++) {
        Instruction ins = code[section][j];
        float a = ins.op==SET ? (float)ins.a : read_hub(ins.a);
        float b = ins.b<0 ? 0 : read_hub(ins.b);
        float c = ins.c<0 ? 0 : read_hub(ins.c);
        float value;
        switch (ins.op) {
            case SET: case COPY: value=a; break;
            case ADD: value=a+b; break;
            case SUB: value=a-b; break;
            case MUL: value=a*b; break;
            case DIV: value=a/b; break;
            case ABS: value=fabsf(a); break;
            case EQ: value=a==b; break;
            case GT: value=a>b; break;
            case SELECT: value=a ? b:c; break;
            default: abort();
        }
        write_hub(ins.d,value);
    }
    work[section] += fj - start_fj;
    ticks[section] += cycles - start_ns;
}

/* Both copy paths issue at the source. A remote destination adds L+1
 * cycles and 256*L fJ to the cost of its local destination write. */
static void copy_links(int column) {
    int links = abs(column-HUB);
    if (links) {
        fj += 256*links;
        transfer_fj += 256*links;
        cycles += links+1;
    }
}

static void receive(FILE *file, int dst) {
    int i = recv_count++ % PORTS;
    if (fread(&port[i],sizeof(float),1,file)!=1) abort();
    fj += 64 + 2*32;
    cycles += 2;
    if (dst>=0) {
        fj += 2*32;
        cycles++;
        copy_links(i);
        write_hub(dst,port[i]);
        copy_local += 2*32 + unit[dst];
    }
}

static void send_word(FILE *file) {
    int i = send_count++ % PORTS;
    float value = read_hub(result);
    assert(value>=0 && value<=9 && value==(int)value);
    copy_links(i);
    port[i] = value;
    copy_local += 2*32 + unit[result];
    fj += 2*32;
    cycles++;
    fj += 2*32 + 64;
    cycles += 2;
    if (fwrite(&port[i],sizeof(float),1,file)!=1) abort();
}

int main(int argc, char **argv) {
    if (argc!=6) return 2;
    int train = atoi(argv[1]), test = atoi(argv[2]);
    if (train<1 || train>10000 || test<1 || test>10000) return 2;
    FILE *program = fopen(argv[3],"rb"), *in = fopen(argv[4],"rb"), *out = fopen(argv[5],"wb");
    if (!program || !in || !out) return 3;
    load_program(program);
    execute(SETUP);
    for (int n=0; n<train+test; n++) {
        if (n==train) execute(FIT);
        int tape = n<train ? BLOCKS : BLOCKS+1;
        uint64_t t0=cycles, e0=fj;
        for (int i=0; i<81; i++) receive(in,image[i]);
        if (n<train) receive(in,label);
        work[tape] += fj-e0;
        ticks[tape] += cycles-t0;
        execute(SHAPE);
        execute(n<train ? LEARN : VOTE);
        if (n>=train) {
            t0=cycles;
            e0=fj;
            send_word(out);
            work[BLOCKS+2] += fj-e0;
            ticks[BLOCKS+2] += cycles-t0;
        }
    }
    assert(fgetc(in)==EOF);
    printf("{\"energy_fJ\":%"PRIu64",\"time_ns\":%"PRIu64
           ",\"input_words\":%"PRIu64",\"output_words\":%"PRIu64
           ",\"copy_links\":%"PRIu64",\"copy_local\":%"PRIu64",\"by_stage\":[",
           fj,cycles,recv_count,send_count,transfer_fj,copy_local);
    for (int j=0; j<BLOCKS+3; j++)
        printf("%s[%"PRIu64",%"PRIu64"]", j ? "," : "", work[j], ticks[j]);
    puts("]}");
    for (int j=0; j<BLOCKS; j++) free(code[j]);
    fclose(program);
    fclose(in);
    return fclose(out);
}
