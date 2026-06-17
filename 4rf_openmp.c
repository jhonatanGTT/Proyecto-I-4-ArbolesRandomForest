#include <stdio.h>
#include <stdlib.h>
#include <omp.h>

#define NUM_TREES 8
#define WORKLOAD 100000000

double construir_arbol(int id)
{
    double resultado = 0.0;

    for(long i = 0; i < WORKLOAD; i++)
    {
        resultado += (i % 100) * 0.000001;
    }

    return resultado + id;
}

int main()
{
    double resultados[NUM_TREES];

    double inicio = omp_get_wtime();

    // Construcción paralela de árboles
    #pragma omp parallel for
    for(int i = 0; i < NUM_TREES; i++)
    {
        resultados[i] = construir_arbol(i);

        printf("Arbol %d construido por hilo %d\n",
               i,
               omp_get_thread_num());
    }

    // Reducción de resultados
    double suma = 0.0;

    #pragma omp parallel for reduction(+:suma)
    for(int i = 0; i < NUM_TREES; i++)
    {
        suma += resultados[i];
    }

    double promedio = suma / NUM_TREES;

    double fin = omp_get_wtime();

    printf("\n===== VERSION PARALELA =====\n");
    printf("Resultado final: %f\n", promedio);
    printf("Tiempo total: %f segundos\n", fin - inicio);

    return 0;
}
