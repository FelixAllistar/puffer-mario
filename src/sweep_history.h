#pragma once
#include <errno.h>
#include <fcntl.h>
#include <float.h>
#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

typedef struct {
    char key[128], distribution[64];
    float min, max;
} PufSweepHistoryParam;

#define TRAIN_RESULT_INLINE_POINTS 64
enum { TRIAL_COMPLETE, TRIAL_PRUNED, TRIAL_FAILED };

typedef struct {
    float steps, score, cost;
} SweepPoint;

typedef struct {
    float score, cost, steps;
    int points;
    float scores[TRAIN_RESULT_INLINE_POINTS];
    float costs[TRAIN_RESULT_INLINE_POINTS];
    float step_points[TRAIN_RESULT_INLINE_POINTS];
    int outcome;
    SweepPoint* extra;
} TrainResult;

static size_t sweep_extra_bytes(int points) {
    return points > TRAIN_RESULT_INLINE_POINTS
        ? (size_t)(points - TRAIN_RESULT_INLINE_POINTS) * sizeof(SweepPoint) : 0;
}

static void sweep_reserve_curve(TrainResult* result) {
    size_t bytes = sweep_extra_bytes(result->points);
    if (bytes && !(result->extra = (SweepPoint*)malloc(bytes))) { perror("sweep curve"); exit(1); }
}

static SweepPoint sweep_point(const TrainResult* result, int idx) {
    if (idx >= TRAIN_RESULT_INLINE_POINTS) return result->extra[idx - TRAIN_RESULT_INLINE_POINTS];
    return (SweepPoint){result->step_points[idx], result->scores[idx], result->costs[idx]};
}

static void sweep_set_point(TrainResult* result, int idx, SweepPoint point) {
    if (idx >= TRAIN_RESULT_INLINE_POINTS) {
        result->extra[idx - TRAIN_RESULT_INLINE_POINTS] = point;
    } else {
        result->step_points[idx] = point.steps;
        result->scores[idx] = point.score;
        result->costs[idx] = point.cost;
    }
}

typedef void (*PufSweepHistoryReplay)(void*, const float*, const TrainResult*, int, int);

static int puf_sweep_valid_result(const TrainResult* result) {
    if (result->outcome < TRIAL_COMPLETE || result->outcome > TRIAL_FAILED ||
            !isfinite(result->cost) || result->cost <= 0 ||
            !isfinite(result->steps) || result->steps < 0) return 0;
    if (result->outcome == TRIAL_FAILED) return result->points == 0;
    if (result->points < 1 || (sweep_extra_bytes(result->points) && !result->extra)) return 0;
    SweepPoint last = {0};
    for (int idx = 0; idx < result->points; ++idx) {
        SweepPoint point = sweep_point(result, idx);
        if (!isfinite(point.score) || !isfinite(point.cost) || point.cost <= 0 ||
                !isfinite(point.steps) || point.steps < 0 ||
                (idx && (point.steps <= last.steps || point.cost < last.cost))) return 0;
        last = point;
    }
    return result->score == last.score && result->cost == last.cost && result->steps == last.steps;
}

static void puf_sweep_history_error(const char* path, const char* reason) {
    fprintf(stderr, "Invalid sweep history %s: %s\n", path, reason);
    exit(1);
}

// A locked, append-only record of completed trials. Parameters are stored in
// their actual units so history remains readable independently of Protein.
// A history written for different search parameters is moved aside (path.old-<time>) and a fresh one
// started, so changing the search never blocks a sweep. Missing parent directories are created.
static void puf_sweep_history_move_aside(FILE* fp, const char* path, const char* reason) {
    char aside[1100];
    snprintf(aside, sizeof(aside), "%s.old-%ld", path, (long)time(NULL));
    fclose(fp);
    if (rename(path, aside)) { perror(aside); exit(1); }
    fprintf(stderr, "Sweep history %s: %s; moved it to %s and starting a fresh history\n", path, reason, aside);
}

static FILE* puf_sweep_history_open(const char* path, PufSweepHistoryParam* defs,
        int dim, PufSweepHistoryReplay replay, void* ctx, int* completed, int* next_run) {
    char parent[1024];
    snprintf(parent, sizeof(parent), "%s", path);
    for (char* c = parent + 1; *c; c++) {
        if (*c != '/') continue;
        *c = 0;
        if (mkdir(parent, 0777) && errno != EEXIST) { perror(parent); exit(1); }
        *c = '/';
    }
    FILE* fp = fopen(path, "a+");
    if (!fp) { perror(path); exit(1); }
    if (flock(fileno(fp), LOCK_EX | LOCK_NB))
        puf_sweep_history_error(path, "another sweep owns this history");
    if (fcntl(fileno(fp), F_SETFD, FD_CLOEXEC)) { perror("fcntl"); exit(1); }
    rewind(fp);
    int c = fgetc(fp);
    rewind(fp);
    if (c == EOF) {
        fprintf(fp, "PUFFER_SWEEP_HISTORY_V2 %d\n", dim);
        for (int i = 0; i < dim; i++)
            fprintf(fp, "%s %.9g %.9g %s\n", defs[i].key, defs[i].min,
                defs[i].max, defs[i].distribution);
        if (fflush(fp) || fsync(fileno(fp))) { perror(path); exit(1); }
        return fp;
    }
    char magic[64]; int count;
    if (fscanf(fp, "%63s %d", magic, &count) != 2 ||
            (strcmp(magic, "PUFFER_SWEEP_HISTORY_V1") && strcmp(magic, "PUFFER_SWEEP_HISTORY_V2")) || count != dim) {
        puf_sweep_history_move_aside(fp, path, "different format or parameter count");
        return puf_sweep_history_open(path, defs, dim, replay, ctx, completed, next_run);
    }
    for (int i = 0; i < dim; i++) {
        char key[128], distribution[64]; float low, high;
        if (fscanf(fp, "%127s %f %f %63s", key, &low, &high, distribution) != 4 ||
                strcmp(key, defs[i].key) || strcmp(distribution, defs[i].distribution) ||
                low != defs[i].min || high != defs[i].max) {
            puf_sweep_history_move_aside(fp, path, "search parameter names/ranges changed");
            return puf_sweep_history_open(path, defs, dim, replay, ctx, completed, next_run);
        }
    }
    float* values = (float*)calloc(dim, sizeof(float));
    char* line = NULL;
    size_t capacity = 0;
    int* runs = NULL;
    int records = 0;
    while (getline(&line, &capacity, fp) >= 0) {
        char* cursor = line + strspn(line, " \t\r\n");
        if (!*cursor) continue;
        TrainResult result = {0};
        int run, failed, used, issued = 0;
        if (sscanf(cursor, "%d %f %f %d %n", &run, &result.score, &result.cost, &failed, &used) != 4 ||
                run < 0 || run == INT_MAX || (failed != 0 && failed != 1))
            puf_sweep_history_error(path, "invalid or truncated trial record");
        cursor += used;
        for (int idx = 0; idx < records; ++idx)
            if (runs[idx] == run) puf_sweep_history_error(path, "duplicate trial id");
        if (records % 64 == 0) runs = (int*)realloc(runs, (records + 64) * sizeof(int));
        runs[records++] = run;
        for (int i = 0; i < dim; i++) {
            float tolerance = 8 * FLT_EPSILON * fmaxf(fabsf(defs[i].min), fabsf(defs[i].max));
            if (sscanf(cursor, "%f %n", &values[i], &used) != 1 || !isfinite(values[i]) ||
                    values[i] < defs[i].min - tolerance || values[i] > defs[i].max + tolerance)
                puf_sweep_history_error(path, "invalid or truncated parameter vector");
            cursor += used;
            values[i] = fminf(defs[i].max, fmaxf(defs[i].min, values[i]));
        }
        if (*cursor) {
            if (sscanf(cursor, "curve %d %d %d %f %n", &issued, &result.outcome,
                    &result.points, &result.steps, &used) != 4 || issued <= run ||
                    issued < *next_run || failed != (result.outcome == TRIAL_FAILED) ||
                    result.points < 0 || (size_t)result.points > strlen(cursor) / 5)
                puf_sweep_history_error(path, "invalid curve header");
            cursor += used;
            sweep_reserve_curve(&result);
            for (int idx = 0; idx < result.points; ++idx) {
                SweepPoint point;
                if (sscanf(cursor, "%f %f %f %n", &point.steps, &point.score, &point.cost, &used) != 3)
                    puf_sweep_history_error(path, "truncated curve");
                sweep_set_point(&result, idx, point);
                cursor += used;
            }
        } else {
            if (strcmp(magic, "PUFFER_SWEEP_HISTORY_V1"))
                puf_sweep_history_error(path, "missing curve");
            result.outcome = failed ? TRIAL_FAILED : TRIAL_COMPLETE;
            result.points = !failed;
            result.scores[0] = result.score;
            result.costs[0] = result.cost;
        }
        if (*cursor || !puf_sweep_valid_result(&result))
            puf_sweep_history_error(path, "invalid trial observations");
        replay(ctx, values, &result, run, issued);
        free(result.extra);
        *completed += !failed;
        if (*next_run <= run) *next_run = run + 1;
        if (*next_run < issued) *next_run = issued;
    }
    if (ferror(fp)) { perror(path); exit(1); }
    free(values);
    free(line);
    free(runs);
    if (fseek(fp, 0, SEEK_END)) { perror(path); exit(1); }
    return fp;
}

static void puf_sweep_history_append(FILE* fp, int run, int issued, const float* values,
        int dim, const TrainResult* result) {
    // Leading newline also separates a complete last record lacking a newline.
    fprintf(fp, "\n%d %.9g %.9g %d", run, result->score, result->cost, result->outcome == TRIAL_FAILED);
    for (int i = 0; i < dim; i++) fprintf(fp, " %.9g", values[i]);
    fprintf(fp, " curve %d %d %d %.9g", issued, result->outcome, result->points, result->steps);
    for (int idx = 0; idx < result->points; ++idx) {
        SweepPoint point = sweep_point(result, idx);
        fprintf(fp, " %.9g %.9g %.9g", point.steps, point.score, point.cost);
    }
    fputc('\n', fp);
    if (ferror(fp) || fflush(fp) || fsync(fileno(fp))) { perror("sweep history"); exit(1); }
}
