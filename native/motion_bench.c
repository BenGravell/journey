// Experimental bulk kernels for the story expert, independent of the
// Legendre RL environment. JS supplies contiguous f64 buffers in WASM memory.
#define EXPORT(x) __attribute__((export_name(#x)))

typedef struct {
  double p, r, b, c, f, g, j;
} Axis;

// Same physical boundary conditions as quinticAxis.js. r = exp(skew).
static Axis fit(double p, double v, double a, double end, double w, double r) {
  const double T = 5;
  double b = T * v / r, c = (T * T * a + 2 * b * r * (r - 1)) / (2 * r * r);
  double d = end - p - b - c, e = T * w * r - b - 2 * c,
         h = T * w * r * (r - 1) - c;
  return (Axis){p,
                r,
                b,
                c,
                10 * d - 4 * e + h,
                -15 * d + 7 * e - 2 * h,
                6 * d - 3 * e + h};
}
static void point(Axis axis, double t, double *out) {
  double r = axis.r, b = axis.b, c = axis.c, f = axis.f, g = axis.g, j = axis.j;
  double u = t / 5, den = 1 + (r - 1) * u, z = r * u / den;
  double dz = r / (5 * den * den), ddz = -2 * (r - 1) * dz / (5 * den);
  double slope = b + z * (2 * c + z * (3 * f + z * (4 * g + 5 * j * z)));
  double second = 2 * c + z * (6 * f + z * (12 * g + 20 * j * z));
  out[0] = axis.p + z * (b + z * (c + z * (f + z * (g + z * j))));
  out[1] = slope * dz;
  out[2] = second * dz * dz + slope * ddz;
}

// One row per proposal. Each output sample stores s, ds, dds, d, dd, ddd.
EXPORT(curves) void curves(const double in[][10], double out[][50][6], int n) {
  for (int i = 0; i < n; i++) {
    const double *a = in[i];
    Axis s = fit(a[0], a[1], a[2], a[3], a[4], 1);
    Axis d = fit(a[5], a[6], a[7], a[8], 0, a[9]);
    for (int k = 0; k < 50; k++) {
      double t = (k + 1) / 10.;
      point(s, t, out[i][k]);
      point(d, t, out[i][k] + 3);
    }
  }
}

// Match the branch-local Newton solve in worldPose.js.
EXPORT(project)
void project(const double segments[][10], const double points[][3],
             double out[][2], int n, int last) {
  for (int k = 0; k < n; k++) {
    const double x = points[k][0], y = points[k][1];
    double station = points[k][2];
    for (int iteration = 0; iteration < 6; iteration++) {
      int i = station <= 0 ? 0 : station >= last ? last : (int)station;
      const double *s = segments[i];
      double t = station - i;
      double dx = x - s[0] - t * s[2], dy = y - s[1] - t * s[3];
      double c = s[4] + t * s[6], v = s[5] + t * s[7];
      double along = dx * c + dy * v;
      double scale = s[2] * c + s[3] * v - dx * s[6] - dy * s[7];
      double step = along / (scale < 0.25 ? 0.25 : scale);
      if (__builtin_fabs(step) < 1e-6 || iteration == 5) {
        double h = __builtin_fabs(c) > __builtin_fabs(v) ? __builtin_fabs(c)
                                                         : __builtin_fabs(v);
        double a = c / h, b = v / h;
        out[k][0] = station;
        out[k][1] = (dy * c - dx * v) / (h * __builtin_sqrt(a * a + b * b)) -
                    (s[8] + t * s[9]);
        break;
      }
      station += step;
    }
  }
}
