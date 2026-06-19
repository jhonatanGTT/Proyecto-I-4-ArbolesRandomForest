#include <stdio.h>
#include <stdlib.h>
#include <float.h>
#include <omp.h>

#define NUM_TREES 300
#define MAX_DEPTH 8
#define MIN_SAMPLES 5
#define NUM_FEATURES 4
#define MTRY 2
#define DATASET_SIZE 1000

typedef struct Node
{
    int feature;
    float threshold;

    int is_leaf;
    int prediction;

    struct Node* left;
    struct Node* right;

} Node;

/* =========================
   UTILIDADES
========================= */

int majority_class(int* y, int* idx, int n)
{
    int c0 = 0, c1 = 0;

    for(int i = 0; i < n; i++)
        (y[idx[i]] == 0) ? c0++ : c1++;

    return (c1 > c0) ? 1 : 0;
}

float gini(int* y, int* idx, int n)
{
    if(n == 0) return 0.0;

    int c0 = 0, c1 = 0;

    for(int i = 0; i < n; i++)
        (y[idx[i]] == 0) ? c0++ : c1++;

    float p0 = (float)c0 / n;
    float p1 = (float)c1 / n;

    return 1.0f - p0*p0 - p1*p1;
}

/* =========================
   FREE
========================= */

void free_tree(Node* node)
{
    if(node == NULL) return;

    free_tree(node->left);
    free_tree(node->right);

    free(node);
}

/* =========================
   HOJA
========================= */

Node* create_leaf(int* y, int* idx, int n)
{
    Node* node = (Node*)malloc(sizeof(Node));

    node->is_leaf = 1;
    node->prediction = majority_class(y, idx, n);

    node->left = NULL;
    node->right = NULL;

    return node;
}

/* =========================
   SPLIT
========================= */

void best_split(
    float X[][NUM_FEATURES],
    int* y,
    int* idx,
    int n,
    int* best_feature,
    float* best_threshold)
{
    float best_g = FLT_MAX;

    int features[NUM_FEATURES];

    for(int i = 0; i < NUM_FEATURES; i++)
        features[i] = i;

    for(int i = 0; i < NUM_FEATURES; i++)
    {
        int j = rand() % NUM_FEATURES;

        int tmp = features[i];
        features[i] = features[j];
        features[j] = tmp;
    }

    for(int f = 0; f < MTRY; f++)
    {
        int feature = features[f];

        for(int i = 0; i < n; i++)
        {
            float threshold = X[idx[i]][feature];

            int left[DATASET_SIZE];
            int right[DATASET_SIZE];

            int l = 0;
            int r = 0;

            for(int j = 0; j < n; j++)
            {
                if(X[idx[j]][feature] <= threshold)
                    left[l++] = idx[j];
                else
                    right[r++] = idx[j];
            }

            if(l == 0 || r == 0)
                continue;

            float g =
                (l * gini(y, left, l) +
                 r * gini(y, right, r)) / n;

            if(g < best_g)
            {
                best_g = g;

                *best_feature = feature;
                *best_threshold = threshold;
            }
        }
    }
}

/* =========================
   ÁRBOL
========================= */

Node* build_tree(
    float X[][NUM_FEATURES],
    int* y,
    int* idx,
    int n,
    int depth)
{
    if(n < MIN_SAMPLES || depth >= MAX_DEPTH)
        return create_leaf(y, idx, n);

    int feature;
    float threshold;

    best_split(
        X,
        y,
        idx,
        n,
        &feature,
        &threshold);

    Node* node = (Node*)malloc(sizeof(Node));

    node->feature = feature;
    node->threshold = threshold;
    node->is_leaf = 0;

    int left[DATASET_SIZE];
    int right[DATASET_SIZE];

    int l = 0;
    int r = 0;

    for(int i = 0; i < n; i++)
    {
        if(X[idx[i]][feature] <= threshold)
            left[l++] = idx[i];
        else
            right[r++] = idx[i];
    }

    node->left =
        build_tree(X, y, left, l, depth + 1);

    node->right =
        build_tree(X, y, right, r, depth + 1);

    return node;
}

/* =========================
   TRAIN
========================= */

Node* train_tree(
    float X[][NUM_FEATURES],
    int* y,
    int n,
    int id)
{
    int idx[DATASET_SIZE];

    for(int i = 0; i < n; i++)
        idx[i] = rand() % n;

    return build_tree(X, y, idx, n, 0);
}

/* =========================
   PREDICT
========================= */

int predict(Node* node, float x[])
{
    if(node->is_leaf)
        return node->prediction;

    if(x[node->feature] <= node->threshold)
        return predict(node->left, x);

    return predict(node->right, x);
}

/* =========================
   MAIN
========================= */

int main()
{
    float X[DATASET_SIZE][NUM_FEATURES];
    int y[DATASET_SIZE];

    srand(1234);

    /* =========================
       GENERAR DATASET
    ========================= */

    for(int i = 0; i < DATASET_SIZE; i++)
    {
        for(int j = 0; j < NUM_FEATURES; j++)
        {
            X[i][j] =
                (float)rand() /
                RAND_MAX * 100.0f;
        }

        y[i] = rand() % 2;
    }

    int n = DATASET_SIZE;

    Node* forest[NUM_TREES];

    /* =========================
       TRAINING OPENMP
    ========================= */

    double start = omp_get_wtime();

    #pragma omp parallel for num_threads(3)
    for(int i = 0; i < NUM_TREES; i++)
    {
        forest[i] =
            train_tree(X, y, n, i);
    }

    float sample[NUM_FEATURES] =
    {
        6.5,
        8.0,
        4.8,
        3.9
    };

    int v0 = 0;
    int v1 = 0;

    /* =========================
       VOTACIÓN
    ========================= */

    #pragma omp parallel for reduction(+:v0,v1)
    for(int i = 0; i < NUM_TREES; i++)
    {
        int p =
            predict(forest[i], sample);

        if(p == 0)
            v0++;
        else
            v1++;
    }

    int final_class =
        (v1 > v0) ? 1 : 0;

    double end = omp_get_wtime();

    /* =========================
       RESULTADOS
    ========================= */

    printf("\n===== RANDOM FOREST OPENMP =====\n\n");

    printf("Dataset: %d muestras\n", n);
    printf("Arboles: %d\n", NUM_TREES);

    printf("\nClase 0: %d votos\n", v0);
    printf("Clase 1: %d votos\n", v1);

    printf("\nResultado final: %d\n",
           final_class);

    printf("\nTiempo: %.6f segundos\n",
           end - start);

    /* =========================
       LIBERAR MEMORIA
    ========================= */

    for(int i = 0; i < NUM_TREES; i++)
        free_tree(forest[i]);

    return 0;
}
