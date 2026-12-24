/* Stand-in for the SWAP library, only to test the coupling itself.
   It is NOT a soil model: recharge [cm/d] = 100 * c * (h0 - head), constant specific yield.
   In MODFLOW 6 this equals a general head boundary with conductance c * area. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#define EXPORT __attribute__((visibility("default")))
EXPORT int BMI_LENVARTYPE = 51, BMI_LENVERSION = 256, BMI_LENCOMPONENTNAME = 256, BMI_LENERRMESSAGE = 1025, BMI_LENVARADDRESS = 256;
static int n; static double sy, c, h0, t; static double *head, *rch, *stor;
EXPORT int initialize(const char *cfg) {
  FILE *f = fopen("swap_stub.txt", "r");
  if (!f) return 1;
  if (fscanf(f, "%d %lf %lf %lf", &n, &sy, &c, &h0) != 4) return 1;
  fclose(f);
  head = calloc(n, sizeof(double)); rch = calloc(n, sizeof(double)); stor = calloc(n, sizeof(double));
  for (int i = 0; i < n; i++) stor[i] = sy;
  return 0; }
EXPORT int finalize(void) { free(head); free(rch); free(stor); return 0; }
EXPORT int prepare_time_step(double *dt) { t += *dt; return 0; }
EXPORT int do_time_step(void) { for (int i = 0; i < n; i++) rch[i] = 100.0 * c * (h0 - head[i]); return 0; }
EXPORT int finalize_time_step(void) { return 0; }
EXPORT int get_version(char *v) { strcpy(v, "stub"); return 0; }
EXPORT int get_component_name(char *v) { strcpy(v, "SWAP stub"); return 0; }
EXPORT int get_last_bmi_error(char *v) { strcpy(v, "swap_stub.txt missing or unknown variable"); return 0; }
EXPORT int get_var_rank(const char *name, int *r) { *r = 1; return 0; }
EXPORT int get_var_type(const char *name, char *v) { strcpy(v, "DOUBLE"); return 0; }
EXPORT int get_var_shape(const char *name, int *s) { s[0] = n; return 0; }
EXPORT int get_value_ptr(const char *name, double **p) {
  if (!strcmp(name, "MODFLOW_groundwater_level")) *p = head;
  else if (!strcmp(name, "SWAP_groundwater_recharge")) *p = rch;
  else if (!strcmp(name, "SWAP_specific_yield")) *p = stor;
  else return 1;
  return 0; }
