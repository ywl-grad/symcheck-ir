module {
  func.func @gemm_ikj(%arg0: memref<4x4xi32>, %arg1: memref<4x4xi32>, %arg2: memref<4x4xi32>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %cM = arith.constant 4 : index
    %cN = arith.constant 4 : index
    %cK = arith.constant 4 : index
    %c0_i32 = arith.constant 0 : i32
    scf.for %i = %c0 to %cM step %c1 {
      scf.for %j = %c0 to %cN step %c1 {
        memref.store %c0_i32, %arg2[%i, %j] : memref<4x4xi32>
      }
    }
    scf.for %i = %c0 to %cM step %c1 {
      scf.for %k = %c0 to %cK step %c1 {
        %a = memref.load %arg0[%i, %k] : memref<4x4xi32>
        scf.for %j = %c0 to %cN step %c1 {
          %c = memref.load %arg2[%i, %j] : memref<4x4xi32>
          %b = memref.load %arg1[%k, %j] : memref<4x4xi32>
          %p = arith.muli %b, %a : i32
          %s = arith.addi %p, %c : i32
          memref.store %s, %arg2[%i, %j] : memref<4x4xi32>
        }
      }
    }
    return
  }
}
