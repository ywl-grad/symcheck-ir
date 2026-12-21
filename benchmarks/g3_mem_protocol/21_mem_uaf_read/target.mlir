module {
  func.func @uaf_read(%arg0: memref<4x4xi32>, %arg1: memref<4x4xi32>, %arg2: memref<4x4xi32>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    %tmp = memref.alloc() : memref<4x4xi32>
    scf.for %i = %c0 to %c4 step %c1 {
      scf.for %j = %c0 to %c4 step %c1 {
        %a = memref.load %arg0[%i, %j] : memref<4x4xi32>
        memref.store %a, %tmp[%i, %j] : memref<4x4xi32>
      }
    }
    memref.dealloc %tmp : memref<4x4xi32>
    scf.for %i = %c0 to %c4 step %c1 {
      scf.for %j = %c0 to %c4 step %c1 {
        %t = memref.load %tmp[%i, %j] : memref<4x4xi32>
        %b = memref.load %arg1[%i, %j] : memref<4x4xi32>
        %v = arith.addi %t, %b : i32
        memref.store %v, %arg2[%i, %j] : memref<4x4xi32>
      }
    }
    return
  }
}
