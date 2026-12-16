#include "xmesh_ibverbs.h"
#include <stdio.h>
#include <stdint.h>

int main() {
    char buf[4096];
    int n_all = xmesh_list_devices(buf, sizeof(buf), 0);
    printf("All IB devices (%d): %s\n", n_all, buf);
    int n_act = xmesh_list_devices(buf, sizeof(buf), 1);
    printf("Active IB devices (%d): %s\n", n_act, buf);

    // Quick imm pack/unpack sanity
    uint32_t imm = xmesh_pack_imm(XMESH_OP_COMBINE, 1, 2, 74, 1024);
    uint32_t op = 0, st = 0, mb = 0, ly = 0, tok = 0;
    xmesh_unpack_imm(imm, &op, &st, &mb, &ly, &tok);
    if (op != XMESH_OP_COMBINE || st != 1 || mb != 2 || ly != 74 || tok != 1024) {
        fprintf(stderr, "ERROR: imm roundtrip mismatch!\n");
        return 1;
    }
    printf("imm pack/unpack sanity PASS (0x%08x)\n", imm);
    return 0;
}
