#include "legendre.h"
#include <stdio.h>

// The story supplies the opening pose and target in its own Frenet frame.
// A single straight segment isolates motion feasibility from map differences.
int main(void) {
  Frenet f = {0};
  Trip *w = &f.trip;
  w->n = 1;
  w->end[0] = 1000;
  double width;
  while (scanf("%lf%lf%lf%lf", &width, &w->speed, &w->lane, &f.lateral_v) ==
         4) {
    graph[VALUES - EDGES] = width;
    f.plan.age = 50;
    float a[FR_ACTIONS];
    for (int i = 0; i < FR_ACTIONS; i++) {
      if (scanf("%f", &a[i]) != 1 || !isfinite(a[i]) || fabs(a[i]) > 1)
        return 1;
    }
    Motion m = choose(&f, a);
    printf("%d", w->invalid);
    for (int i = 0; i <= 50; i++) {
      double t = i / 10.;
      printf(" %.17g %.17g", longitudinal(&m, t).p, sample_axis(&m.d, t).p);
    }
    putchar('\n');
  }
  return feof(stdin) ? 0 : 1;
}
