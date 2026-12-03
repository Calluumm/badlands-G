//~#~#~#~#~#~#~#~#~#~#~#~#~#~#~#~#~#~#~#~#~#~#~#~#~#~#~#~#~#~#~#~#~#~#~#~#~#~#~#~#~#~//
//                                                                                   //
//  This file forms part of the Badlands surface processes modelling application.    //
//                                                                                   //
//  For full license and copyright information, please refer to the LICENSE.md file  //
//  located at the project root, or contact the authors.                             //
//                                                                                   //
//~#~#~#~#~#~#~#~#~#~#~#~#~#~#~#~#~#~#~#~#~#~#~#~#~#~#~#~#~#~#~#~#~#~#~#~#~#~#~#~#~#~//

// This module computes the Single Flow Direction for any given surface.

#include <stdio.h>
#ifdef _OPENMP
#include <omp.h>
#endif

#define MAX_NEIGHBOURS 20

static int sfdbackend = 0;
#ifdef _OPENMP
static int sfdwarned = 0;
#endif

void setSfdBackend(int *backend, int *status)
{
    *status = 0;
    if (*backend == 0) {
        sfdbackend = 0;
        return;
    }
#ifdef _OPENMP
    if (*backend == 1) {
        sfdbackend = 1;
        return;
    }
    if (*backend == 2) {
        int initial = 1;
        if (omp_get_num_devices() < 1) {
            *status = 2;
            return;
        }
        #pragma omp target map(tofrom:initial) device(0)
        initial = omp_is_initial_device();
        if (initial) {
            *status = 2;
            return;
        }
        sfdbackend = 2;
        return;
    }
#else
    if (*backend == 1 || *backend == 2) {
        *status = 1;
        return;
    }
#endif
    *status = 3;
}

#ifdef _OPENMP
static int useSfdParallel(const int *ids, int local, int global)
{
    if (sfdbackend == 0) return 0;
    if (local == global) {
        int i;
        for (i = 0; i < local; i++) {
            if (ids[i] != i) break;
        }
        if (i == local) return 1;
    }
    if (!sfdwarned) {
        fprintf(stderr, "sfd error, serial kernels ordering issue.\n");
        sfdwarned = 1;
    }
    return 0;
}

#pragma omp declare target
static void selectDirection(int gid, const double *filled, const double *elevation,
                            int neighbours[][MAX_NEIGHBOURS], int *base,
                            int *receiver, double *maxheight, double *maxdepth)
{
    int lowest = gid;
    double height = 1.e6;
    double depth = 0.;
    for (int p = 0; p < MAX_NEIGHBOURS; p++) {
        int neighbour = neighbours[gid][p];
        if (neighbour < 0) break;
        if (filled[neighbour] < filled[lowest]) lowest = neighbour;
        double difference = elevation[neighbour] - elevation[gid];
        if (difference >= 0. && difference < height) height = difference;
        if (difference > depth) depth = difference;
    }
    receiver[gid] = lowest;
    base[gid] = gid == lowest ? gid : -1;
    maxheight[gid] = height > 9.99e5 ? 0. : height;
    maxdepth[gid] = depth;
}

static void selectBase(int gid, const double *elevation,
                       int neighbours[][MAX_NEIGHBOURS], int *base, int *receiver)
{
    int lowest = gid;
    for (int p = 0; p < MAX_NEIGHBOURS; p++) {
        int neighbour = neighbours[gid][p];
        if (neighbour < 0) break;
        if (elevation[neighbour] < elevation[lowest]) lowest = neighbour;
    }
    receiver[gid] = lowest;
    base[gid] = gid == lowest ? gid : -1;
}

static void diffuseNode(int gid, const double *elevation, const int *border,
                        int neighbours[][MAX_NEIGHBOURS],
                        double edges[][MAX_NEIGHBOURS],
                        double distances[][MAX_NEIGHBOURS], double *diffusion)
{
    double result = 0.;
    if (border[gid] > 0) {
        for (int p = 0; p < MAX_NEIGHBOURS; p++) {
            int neighbour = neighbours[gid][p];
            if (neighbour < 0) break;
            if (distances[gid][p] > 0. &&
                (border[neighbour] > 0 || elevation[neighbour] < elevation[gid])) {
                result += edges[gid][p] * (elevation[neighbour] - elevation[gid]) / distances[gid][p];
            }
        }
    }
    diffusion[gid] = result;
}
#pragma omp end declare target
#endif

void dirview(double pyElev[], double pyZ[], int pyNgbs[][MAX_NEIGHBOURS], double pyEdge[][MAX_NEIGHBOURS],
    double pyDist[][MAX_NEIGHBOURS], int pyGIDs[], double sealimit, int pyBase[],
    int pyRcv[], int pylocalNb, int pyglobalNb)
{
    int i;

    for (i = 0; i < pyglobalNb; i++) {
        pyBase[i] = -1;
        pyRcv[i] = -1;
    }

    int k;
    for (k = 0; k < pylocalNb; k++) {
        int gid = pyGIDs[k];
        int lowestID = gid;
        int p;

        for (p = 0; p < MAX_NEIGHBOURS; p++) {
            int ngbid = pyNgbs[gid][p];
            if (ngbid < 0) {
                break;
            }

            if (pyElev[ngbid] < pyElev[lowestID]) {
                lowestID = ngbid;
            }
        }

        pyRcv[gid] = lowestID;
        if (pyZ[gid] < sealimit) {
            pyRcv[gid] = gid;
        }

        if (gid == pyRcv[gid]) {
            pyBase[gid] = gid;
        }
    }
}

void directions(double pyElev[], double pyZ[], int pyNgbs[][MAX_NEIGHBOURS], double pyEdge[][MAX_NEIGHBOURS],
    double pyDist[][MAX_NEIGHBOURS], int pyGIDs[], int pyBase[],
    int pyRcv[], double pyMaxh[], double pyMaxDep[],
    int pylocalNb, int pyglobalNb)
{
#ifdef _OPENMP
    if (useSfdParallel(pyGIDs, pylocalNb, pyglobalNb)) {
        if (sfdbackend == 2) {
            #pragma omp target teams distribute parallel for device(0) \
                map(to:pyElev[0:pyglobalNb],pyZ[0:pyglobalNb],pyNgbs[0:pyglobalNb]) \
                map(from:pyBase[0:pyglobalNb],pyRcv[0:pyglobalNb],pyMaxh[0:pyglobalNb],pyMaxDep[0:pyglobalNb])
            for (int gid = 0; gid < pyglobalNb; gid++)
                selectDirection(gid, pyElev, pyZ, pyNgbs, pyBase, pyRcv, pyMaxh, pyMaxDep);
        } else {
            #pragma omp parallel for schedule(static)
            for (int gid = 0; gid < pyglobalNb; gid++)
                selectDirection(gid, pyElev, pyZ, pyNgbs, pyBase, pyRcv, pyMaxh, pyMaxDep);
        }
        return;
    }
#endif
    int i;

    for (i = 0; i < pyglobalNb; i++) {
        pyBase[i] = -1;
        pyRcv[i] = -1;
        pyMaxh[i] = 1.e6;
        pyMaxDep[i] = 0.;
    }

    int k;
    for (k = 0; k < pylocalNb; k++) {
        int gid = pyGIDs[k];
        int lowestID = gid;
        double diffH = 1.e6;
        double diffD = 0.;
        int p;

        for (p = 0; p < MAX_NEIGHBOURS; p++) {
            int ngbid = pyNgbs[gid][p];
            if (ngbid < 0) {
                break;
            }

            if (pyElev[ngbid] < pyElev[lowestID]) {
                lowestID = ngbid;
            }

            double dh = pyZ[ngbid] - pyZ[gid];

            if (dh >= 0. && dh < diffH) {
                diffH = dh;
            }

            if (dh > diffD) {
                diffD = dh;
            }
        }

        pyRcv[gid] = lowestID;

        if (gid == pyRcv[gid]) {
            pyBase[gid] = gid;
        }

        if (diffH > 9.99e5) {
            diffH = 0.;
        }

        pyMaxh[gid] = diffH;
        pyMaxDep[gid] = diffD;
    }
}

void directions_base(double pyZ[], int pyNgbs[][MAX_NEIGHBOURS], double pyEdge[][MAX_NEIGHBOURS],
    double pyDist[][MAX_NEIGHBOURS], int pyGIDs[], int pyBase[],
    int pyRcv[], int pyglobalNb)
{
#ifdef _OPENMP
    if (useSfdParallel(pyGIDs, pyglobalNb, pyglobalNb)) {
        if (sfdbackend == 2) {
            #pragma omp target teams distribute parallel for device(0) \
                map(to:pyZ[0:pyglobalNb],pyNgbs[0:pyglobalNb]) \
                map(from:pyBase[0:pyglobalNb],pyRcv[0:pyglobalNb])
            for (int gid = 0; gid < pyglobalNb; gid++)
                selectBase(gid, pyZ, pyNgbs, pyBase, pyRcv);
        } else {
            #pragma omp parallel for schedule(static)
            for (int gid = 0; gid < pyglobalNb; gid++)
                selectBase(gid, pyZ, pyNgbs, pyBase, pyRcv);
        }
        return;
    }
#endif
    int i;

    for (i = 0; i < pyglobalNb; i++) {
        pyBase[i] = -1;
        pyRcv[i] = -1;
    }

    int k;
    for (k = 0; k < pyglobalNb; k++) {
        int gid = pyGIDs[k];
        int lowestID = gid;
        double diffD = 0.;
        int p;

        for (p = 0; p < MAX_NEIGHBOURS; p++) {
            int ngbid = pyNgbs[gid][p];
            if (ngbid < 0) {
                break;
            }

            if (pyZ[ngbid] < pyZ[lowestID]) {
                lowestID = ngbid;
            }

            double dh = pyZ[ngbid] - pyZ[gid];

            if (dh > diffD) {
                diffD = dh;
            }
        }

        pyRcv[gid] = lowestID;
        if (gid == pyRcv[gid]) {
            pyBase[gid] = gid;
        }
    }
}

void diffusion(double pyZ[], int pyBord[], int pyNgbs[][MAX_NEIGHBOURS], double pyEdge[][MAX_NEIGHBOURS],
    double pyDist[][MAX_NEIGHBOURS], int pyGIDs[], double pyDiff[], int pylocalNb, int pyglobalNb)
{
#ifdef _OPENMP
    if (useSfdParallel(pyGIDs, pylocalNb, pyglobalNb)) {
        if (sfdbackend == 2) {
            #pragma omp target teams distribute parallel for device(0) \
                map(to:pyZ[0:pyglobalNb],pyBord[0:pyglobalNb],pyNgbs[0:pyglobalNb], \
                    pyEdge[0:pyglobalNb],pyDist[0:pyglobalNb]) \
                map(from:pyDiff[0:pyglobalNb])
            for (int gid = 0; gid < pyglobalNb; gid++)
                diffuseNode(gid, pyZ, pyBord, pyNgbs, pyEdge, pyDist, pyDiff);
        } else {
            #pragma omp parallel for schedule(static)
            for (int gid = 0; gid < pyglobalNb; gid++)
                diffuseNode(gid, pyZ, pyBord, pyNgbs, pyEdge, pyDist, pyDiff);
        }
        return;
    }
#endif
    int i;

    for (i = 0; i < pyglobalNb; i++) {
        pyDiff[i] = 0.;
    }

    int k;
    for (k = 0; k < pylocalNb; k++) {
        int gid = pyGIDs[k];
        int p;
        if (pyBord[gid]>0) {
          for (p = 0; p < MAX_NEIGHBOURS; p++) {
              int ngbid = pyNgbs[gid][p];
              if (ngbid < 0) {
                  break;
              }
              if (pyBord[ngbid]>0 && pyDist[gid][p] > 0.){
                pyDiff[gid] += pyEdge[gid][p] * (pyZ[ngbid] - pyZ[gid]) / pyDist[gid][p];
              }
              if (pyBord[ngbid]<1){
                if (pyZ[ngbid] < pyZ[gid] && pyDist[gid][p] > 0.){
                  pyDiff[gid] += pyEdge[gid][p] * (pyZ[ngbid] - pyZ[gid]) / pyDist[gid][p];
                }
              }
          }
        }
    }
}

#ifdef _OPENMP
#pragma omp declare target
#endif
static double weightedDiffusion(int gid, const double *elevation, const int *border,
                                 int neighbours[][MAX_NEIGHBOURS],
                                 double weights[][MAX_NEIGHBOURS],
                                 double distances[][MAX_NEIGHBOURS])
{
    double result = 0.;
    if (border[gid] > 0) {
        for (int p = 0; p < MAX_NEIGHBOURS; p++) {
            int neighbour = neighbours[gid][p];
            if (neighbour < 0) break;
            if (distances[gid][p] > 0. &&
                (border[neighbour] > 0 || elevation[neighbour] < elevation[gid])) {
                result += weights[gid][p] * (elevation[neighbour] - elevation[gid]);
            }
        }
    }
    return result;
}
#ifdef _OPENMP
#pragma omp end declare target
#endif

void diffusionWeighted(double elevation[], int border[], int neighbours[][MAX_NEIGHBOURS],
                       double weights[][MAX_NEIGHBOURS], double distances[][MAX_NEIGHBOURS],
                       int ids[], double diffusion[], int local, int global)
{
#ifdef _OPENMP
    if (useSfdParallel(ids, local, global)) {
        if (sfdbackend == 2) {
            #pragma omp target teams distribute parallel for device(0) \
                map(to:elevation[0:global],border[0:global],neighbours[0:global], \
                    weights[0:global],distances[0:global]) map(from:diffusion[0:global])
            for (int gid = 0; gid < global; gid++)
                diffusion[gid] = weightedDiffusion(gid, elevation, border, neighbours, weights, distances);
        } else {
            #pragma omp parallel for schedule(static)
            for (int gid = 0; gid < global; gid++)
                diffusion[gid] = weightedDiffusion(gid, elevation, border, neighbours, weights, distances);
        }
        return;
    }
#endif
    for (int i = 0; i < global; i++) diffusion[i] = 0.;
    for (int k = 0; k < local; k++) {
        int gid = ids[k];
        diffusion[gid] += weightedDiffusion(gid, elevation, border, neighbours, weights, distances);
    }
}

void diffnlcfl(double pySc[], double pyKd[], double pyZ[], int pyBord[], int pyNgbs[][MAX_NEIGHBOURS],
    double pyDist[][MAX_NEIGHBOURS], int pyGIDs[], double pyCFL[], int pylocalNb, int pyglobalNb)
{
    pyCFL[0] = 1.e6;

    int k;
    double Sc2 = pySc[0] * pySc[0];
    double kd = 20. * pyKd[0];

    for (k = 0; k < pylocalNb; k++) {
        int gid = pyGIDs[k];
        int p;
        if (pyBord[gid]>0) {
          for (p = 0; p < MAX_NEIGHBOURS; p++) {
              int ngbid = pyNgbs[gid][p];
              if (ngbid < 0) {
                  break;
              }
              if (pyBord[ngbid]>0 && pyDist[gid][p] > 0.){
                double dh = pyZ[ngbid] - pyZ[gid];
                if (dh < 0.){
                  dh = -dh;
                }
                double num = pyDist[gid][p] * pyDist[gid][p] - (dh / Sc2);
                if (num > 0.){
                  if (pyCFL[0] > num / kd){
                    pyCFL[0] = num / kd;
                  }
                }
              }
              if (pyBord[ngbid]<1){
                if (pyZ[ngbid] < pyZ[gid] && pyDist[gid][p] > 0.){
                  double dh = pyZ[ngbid] - pyZ[gid];
                  if (dh < 0.){
                    dh = -dh;
                  }
                  double num = pyDist[gid][p] * pyDist[gid][p] - (dh / Sc2);
                  if (num > 0.){
                    if (pyCFL[0] > num / kd){
                      pyCFL[0] = num / kd;
                    }
                  }
                }
              }
          }
        }
    }
}


void diffusionnl(double pySc[], double pyZ[], int pyBord[], int pyNgbs[][MAX_NEIGHBOURS], double pyEdge[][MAX_NEIGHBOURS],
    double pyDist[][MAX_NEIGHBOURS], int pyGIDs[], double pyDiff[], int pylocalNb, int pyglobalNb)
{
    int i;

    for (i = 0; i < pyglobalNb; i++) {
        pyDiff[i] = 0.;
    }

    int k;
    double Sc2 = pySc[0] * pySc[0];

    for (k = 0; k < pylocalNb; k++) {
        int gid = pyGIDs[k];
        int p;
        if (pyBord[gid]>0) {
          for (p = 0; p < MAX_NEIGHBOURS; p++) {
              int ngbid = pyNgbs[gid][p];
              if (ngbid < 0) {
                  break;
              }
              if (pyBord[ngbid]>0 && pyDist[gid][p] > 0.){
                double dh = (pyZ[ngbid] - pyZ[gid]) / pyDist[gid][p];
                double denom = 1. - ( dh*dh / Sc2 );
                if (denom < 0.1){
                  denom = 0.1;
                }
                if (denom>0.){
                  pyDiff[gid] += pyEdge[gid][p] * dh / denom;
                }
              }
              if (pyBord[ngbid]<1){
                if (pyZ[ngbid] < pyZ[gid] && pyDist[gid][p] > 0.){
                  double dh = (pyZ[ngbid] - pyZ[gid]) / pyDist[gid][p];
                  double denom = 1. - ( dh*dh / Sc2 );
                  if (denom < 0.1){
                    denom = 0.1;
                  }
                  pyDiff[gid] += pyEdge[gid][p] * dh / denom;
                }
              }
          }
        }
    }
}

void diffusionero(double pyZ[], int pyBord[], int pyNgbs[][MAX_NEIGHBOURS], double pyEdge[][MAX_NEIGHBOURS],
    double pyDist[][MAX_NEIGHBOURS], int pyGIDs[], double pyEro[], int pylocalNb, int pyglobalNb)
{
    int i;

    for (i = 0; i < pyglobalNb; i++) {
        pyEro[i] = 0.;
    }

    int k;
    for (k = 0; k < pylocalNb; k++) {
        int gid = pyGIDs[k];
        int p;
        if (pyBord[gid]>0) {
          for (p = 0; p < MAX_NEIGHBOURS; p++) {
              int ngbid = pyNgbs[gid][p];
              if (ngbid < 0) {
                  break;
              }
              if (pyBord[ngbid]>0 && pyZ[gid] > pyZ[ngbid] && pyDist[gid][p] > 0.){
                pyEro[gid] += pyEdge[gid][p] * (pyZ[ngbid] - pyZ[gid]) / pyDist[gid][p];
              }
              if (pyBord[ngbid]<1){
                if (pyZ[ngbid] < pyZ[gid] && pyDist[gid][p] > 0. ){
                  pyEro[gid] += pyEdge[gid][p] * (pyZ[ngbid] - pyZ[gid]) / pyDist[gid][p];
                }
              }
          }
        }
    }
}

void diffusionmarine(double pyZ[], int pyBord[], int pyDep[], int pyNgbs[][MAX_NEIGHBOURS], double pyEdge[][MAX_NEIGHBOURS],
    double pyDist[][MAX_NEIGHBOURS], int pyGIDs[], double pyDiff[], int pylocalNb, int pyglobalNb)
{
    int i;

    for (i = 0; i < pyglobalNb; i++) {
        pyDiff[i] = 0.;
    }

    int k;
    for (k = 0; k < pylocalNb; k++) {
        int gid = pyGIDs[k];
        int p;
        if (pyBord[gid]>0.) {
          for (p = 0; p < MAX_NEIGHBOURS; p++) {
              int ngbid = pyNgbs[gid][p];
              if (ngbid < 0) {
                  break;
              }
              if (pyBord[ngbid]>0){
                if(pyDep[gid] > 0 && pyZ[gid] > pyZ[ngbid] && pyDist[gid][p] > 0.) {
                  pyDiff[gid] += pyEdge[gid][p] * (pyZ[ngbid] - pyZ[gid]) / pyDist[gid][p];
                }
                if(pyDep[ngbid] > 0 && pyZ[gid] < pyZ[ngbid] && pyDist[gid][p] > 0.) {
                  pyDiff[gid] += pyEdge[gid][p] * (pyZ[ngbid] - pyZ[gid]) / pyDist[gid][p];
                }
              }
              if (pyBord[ngbid]<1){
                if (pyZ[ngbid] < pyZ[gid] && pyDep[gid] > 0 && pyDist[gid][p] > 0.){
                  pyDiff[gid] += pyEdge[gid][p] * (pyZ[ngbid] - pyZ[gid]) / pyDist[gid][p];
                }
              }
          }
        }
    }
}
