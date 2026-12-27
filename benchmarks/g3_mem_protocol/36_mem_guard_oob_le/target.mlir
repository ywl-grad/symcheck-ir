module {
  func.func @gemm_tiled_5x5(%arg0: memref<5x5xi32>, %arg1: memref<5x5xi32>, %arg2: memref<5x5xi32>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c5 = arith.constant 5 : index
    %cB = arith.constant 5 : index
    %c6 = arith.constant 6 : index
    %z = arith.constant 0 : i32
    scf.for %i = %c0 to %c5 step %c1 {
      scf.for %j = %c0 to %c5 step %c1 {
        memref.store %z, %arg2[%i, %j] : memref<5x5xi32>
      }
    }
    scf.for %bi = %c0 to %c6 step %c2 {
      scf.for %bj = %c0 to %c6 step %c2 {
        scf.for %bk = %c0 to %c6 step %c2 {
          scf.for %ii = %c0 to %c2 step %c1 {
            %i = arith.addi %bi, %ii : index
            %ci = arith.cmpi sle, %i, %cB : index
            scf.if %ci {
              scf.for %jj = %c0 to %c2 step %c1 {
                %j = arith.addi %bj, %jj : index
                %cj = arith.cmpi sle, %j, %cB : index
                scf.if %cj {
                  scf.for %kk = %c0 to %c2 step %c1 {
                    %k = arith.addi %bk, %kk : index
                    %ck = arith.cmpi slt, %k, %c5 : index
                    scf.if %ck {
                      %c = memref.load %arg2[%i, %j] : memref<5x5xi32>
                      %a = memref.load %arg0[%i, %k] : memref<5x5xi32>
                      %b = memref.load %arg1[%k, %j] : memref<5x5xi32>
                      %p = arith.muli %a, %b : i32
                      %s = arith.addi %c, %p : i32
                      memref.store %s, %arg2[%i, %j] : memref<5x5xi32>
                    }
                  }
                }
              }
            }
          }
        }
      }
    }
    return
  }
}
