/* Interpreter for the compressed v4 trace from grid.py. Little-endian, IEEE binary32.
   Run in a private directory with cf36.bin and tape.f32. No test-label input.
   Use the audit argument to count every executed hub operand independently. */
#include <float.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _MSC_VER
#pragma float_control(precise, on)
#pragma fp_contract(off)
#endif

enum { N = 10000, D = 36, COLS = 250, HUB = 124, CAP = 12288, PIXELS = 81 };
enum { SET, COPY, ADD, SUB, MUL, DIV, EQ, LT, GE, SELECT };
enum { SETUP, PROJECT, LEARN, FIT, CLASSIFY, BLOCKS };
typedef struct { int32_t op, dst, a, b, c; } Inst;
typedef struct { int32_t length; Inst *code; } Block;
static Block blocks[BLOCKS];
static int32_t last, label, winner, pixels[PIXELS], z[D];
static float scratch[COLS][CAP];
static uint64_t accesses[CAP];
static int audit;
static const int arity[] = {0, 1, 2, 2, 2, 2, 2, 2, 2, 3};

static void check(int ok, const char *reason) {
    if (!ok) {
        fprintf(stderr, "cf36: %s\n", reason);
        exit(1);
    }
}

static FILE *open_file(const char *name, const char *mode) {
    FILE *file = fopen(name, mode);
    check(file != NULL, name);
    return file;
}

static void read_all(FILE *file, void *ptr, size_t len) {
    check(fread(ptr, 1, len, file) == len, "truncated input");
}

static void done(FILE *file) {
    check(fgetc(file) == EOF && !ferror(file), "extra data or read error");
    check(!fclose(file), "close input");
}

static void save(const char *name, const void *ptr, size_t len) {
    FILE *file = open_file(name, "wb");
    check(fwrite(ptr, 1, len, file) == len && !fclose(file), "write");
}

static void slot(int32_t addr) {
    check(addr >= 1 && addr <= last, "bad hub slot");
}

static void load_program(void) {
    FILE *file = open_file("cf36.bin", "rb");
    int32_t magic;
    read_all(file, &magic, 4);
    check(magic == 0x43463336, "wrong magic");
    read_all(file, &last, 4);
    check(last > 0 && last < CAP, "invalid allocation");
    read_all(file, &label, 4);
    read_all(file, &winner, 4);
    read_all(file, pixels, sizeof(pixels));
    read_all(file, z, sizeof(z));
    slot(label);
    slot(winner);
    for (int i = 0; i < PIXELS; ++i) slot(pixels[i]);
    for (int i = 0; i < D; ++i) slot(z[i]);
    for (int i = 0; i < BLOCKS; ++i) {
        Block *b = &blocks[i];
        read_all(file, &b->length, 4);
        check(b->length > 0 && b->length < 1000000, "block size");
        size_t bytes = sizeof(Inst) * (size_t)b->length;
        b->code = (Inst *)malloc(bytes);
        check(b->code != NULL, "memory");
        read_all(file, b->code, bytes);
        for (int j = 0; j < b->length; ++j) {
            Inst s = b->code[j];
            check(s.op >= SET && s.op <= SELECT, "opcode");
            slot(s.dst);
            if (arity[s.op] >= 1) slot(s.a);
            if (arity[s.op] >= 2) slot(s.b);
            if (arity[s.op] >= 3) slot(s.c);
        }
    }
    done(file);
}

static void execute(int block) {
    float *m = scratch[HUB];
    const Inst *pc = blocks[block].code, *end = pc + blocks[block].length;
    for (; pc != end; ++pc) {
        Inst s = *pc;
        if (audit) {
            if (arity[s.op] >= 1) ++accesses[s.a];
            if (arity[s.op] >= 2) ++accesses[s.b];
            if (arity[s.op] >= 3) ++accesses[s.c];
            ++accesses[s.dst];
        }
        float v;
        switch (s.op) {
            case SET:    v = (float)s.a; break;
            case COPY:   v = m[s.a]; break;
            case ADD:    v = m[s.a] + m[s.b]; break;
            case SUB:    v = m[s.a] - m[s.b]; break;
            case MUL:    v = m[s.a] * m[s.b]; break;
            case DIV:    v = m[s.a] / m[s.b]; break;
            case EQ:     v = (float)(m[s.a] == m[s.b]); break;
            case LT:     v = (float)(m[s.a] < m[s.b]); break;
            case GE:     v = (float)(m[s.a] >= m[s.b]); break;
            case SELECT: {
                float test = m[s.a], yes = m[s.b], no = m[s.c];
                v = test != 0.0f ? yes : no;
                break;
            }
            default: exit(1);
        }
        check(isfinite(v), "nonfinite result");
        m[s.dst] = v;
    }
}

static void receive(FILE *input, int *pos, const int32_t *dest, int count) {
    for (int j = 0; j < count; ++j) {
        int owner = (*pos)++ % COLS;
        read_all(input, &scratch[owner][0], 4);         /* recv at P(owner,0) */
        check(isfinite(scratch[owner][0]), "nonfinite tape word");
        scratch[HUB][dest[j]] = scratch[owner][0];     /* copy issued there */
        if (audit) ++accesses[dest[j]];
    }
}

static void cache(int i, int store) {
    int off = 1 + (i % 30) / 2;
    int owner = HUB + (i % 2 ? off : -off);
    int first = 1 + D * (i / 30);
    check(first + D <= CAP, "cache spill");
    for (int j = 0; j < D; ++j) {
        /* All copies are issued at the hub, in feature order. */
        if (store) scratch[owner][first + j] = scratch[HUB][z[j]];
        else scratch[HUB][z[j]] = scratch[owner][first + j];
        if (audit) ++accesses[z[j]];
    }
}

int main(int argc, char **argv) {
    check(sizeof(float) == 4 && sizeof(Inst) == 20 && FLT_RADIX == 2 &&
          FLT_MANT_DIG == 24 && FLT_MAX_EXP == 128 && FLT_EVAL_METHOD == 0,
          "need binary32, no excess precision");
    audit = argc == 2 && strcmp(argv[1], "audit") == 0;
    check(argc == 1 || audit, "usage: cf36 [audit]");
    load_program();
    FILE *input = open_file("tape.f32", "rb");
    int pos = 0;
    static float output[N];
    execute(SETUP);
    for (int i = 0; i < N; ++i) {
        receive(input, &pos, pixels, PIXELS);
        execute(PROJECT);
        cache(i, 1);
    }
    for (int i = 0; i < N; ++i) {
        receive(input, &pos, &label, 1);
        cache(i, 0);
        execute(LEARN);
    }
    execute(FIT);
    for (int i = 0; i < N; ++i) {
        receive(input, &pos, pixels, PIXELS);
        execute(PROJECT);
        execute(CLASSIFY);
        int owner = i % COLS;
        if (audit) ++accesses[winner];
        scratch[owner][0] = scratch[HUB][winner];       /* copy issued by hub */
        output[i] = scratch[owner][0];                  /* send at P(owner,0) */
    }
    check(pos == 163 * N, "input length");
    done(input);
    save("out.f32", output, sizeof(output));
    if (audit) save("accesses.u64", accesses + 1, (size_t)last * sizeof(uint64_t));
    for (int i = 0; i < BLOCKS; ++i) free(blocks[i].code);
    return 0;
}
