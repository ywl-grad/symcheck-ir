module {
  func.func @gemm_ikj(%arg0: memref<6x7xi32>, %arg1: memref<7x5xi32>, %arg2: memref<6x5xi32>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %cM = arith.constant 6 : index
    %cN = arith.constant 5 : index
    %cK = arith.constant 7 : index
    %c0_i32 = arith.constant 0 : i32
    scf.for %i = %c0 to %cM step %c1 {
      scf.for %j = %c0 to %cN step %c1 {
        memref.store %c0_i32, %arg2[%i, %j] : memref<6x5xi32>
      }
    }
    scf.for %i = %c0 to %cM step %c1 {
      scf.for %k = %c0 to %cK step %c1 {
        %a = memref.load %arg0[%i, %k] : memref<6x7xi32>
        scf.for %j = %c0 to %cN step %c1 {
          %c = memref.load %arg2[%i, %j] : memref<6x5xi32>
          %b = memref.load %arg1[%k, %j] : memref<7x5xi32>
          %p = arith.muli %b, %a : i32
          %s = arith.addi %p, %c : i32
          memref.store %s, %arg2[%i, %j] : memref<6x5xi32>
        }
      }
    }
    return
  }
}
