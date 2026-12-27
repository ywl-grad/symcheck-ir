module {
  func.func @fused_gemm_relu(%arg0: memref<4x4xi32>, %arg1: memref<4x4xi32>, %arg2: memref<4x4xi32>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    %z = arith.constant 0 : i32
    scf.for %i = %c0 to %c4 step %c1 {
      scf.for %j = %c0 to %c4 step %c1 {
        memref.store %z, %arg2[%i, %j] : memref<4x4xi32>
      }
    }
    scf.for %i = %c0 to %c4 step %c1 {
      scf.for %k = %c0 to %c4 step %c1 {
        scf.for %j = %c0 to %c4 step %c1 {
          %c = memref.load %arg2[%i, %j] : memref<4x4xi32>
          %a = memref.load %arg0[%i, %k] : memref<4x4xi32>
          %b = memref.load %arg1[%k, %j] : memref<4x4xi32>
          %p = arith.muli %b, %a : i32
          %s = arith.addi %p, %c : i32
          memref.store %s, %arg2[%i, %j] : memref<4x4xi32>
        }
      }
    }
    scf.for %i = %c0 to %c4 step %c1 {
      scf.for %j = %c0 to %c4 step %c1 {
        %v = memref.load %arg2[%i, %j] : memref<4x4xi32>
        %pos = arith.cmpi sgt, %v, %z : i32
        %out = arith.select %pos, %v, %z : i32
        memref.store %out, %arg2[%i, %j] : memref<4x4xi32>
      }
    }
    return
  }
}
