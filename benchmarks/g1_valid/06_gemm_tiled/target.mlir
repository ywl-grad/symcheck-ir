module {
  func.func @gemm_tiled(%arg0: memref<4x4xi32>, %arg1: memref<4x4xi32>, %arg2: memref<4x4xi32>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %cT = arith.constant 2 : index
    %cN = arith.constant 4 : index
    %c0_i32 = arith.constant 0 : i32
    scf.for %i = %c0 to %cN step %c1 {
      scf.for %j = %c0 to %cN step %c1 {
        memref.store %c0_i32, %arg2[%i, %j] : memref<4x4xi32>
      }
    }
    scf.for %bi = %c0 to %cN step %cT {
      scf.for %bj = %c0 to %cN step %cT {
        scf.for %bk = %c0 to %cN step %cT {
          scf.for %ii = %c0 to %cT step %c1 {
            %i = arith.addi %bi, %ii : index
            scf.for %jj = %c0 to %cT step %c1 {
              %j = arith.addi %bj, %jj : index
              scf.for %kk = %c0 to %cT step %c1 {
                %k = arith.addi %bk, %kk : index
                %c = memref.load %arg2[%i, %j] : memref<4x4xi32>
                %a = memref.load %arg0[%i, %k] : memref<4x4xi32>
                %b = memref.load %arg1[%k, %j] : memref<4x4xi32>
                %p = arith.muli %a, %b : i32
                %s = arith.addi %p, %c : i32
                memref.store %s, %arg2[%i, %j] : memref<4x4xi32>
              }
            }
          }
        }
      }
    }
    return
  }
}
