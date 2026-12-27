module {
  func.func @clamp(%arg0: memref<4x4xi32>, %arg1: memref<4x4xi32>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    %z = arith.constant 0 : i32
    %ten = arith.constant 10 : i32
    scf.for %i = %c0 to %c4 step %c1 {
      scf.for %j = %c0 to %c4 step %c1 {
        %a = memref.load %arg0[%i, %j] : memref<4x4xi32>
        %lt0 = arith.cmpi slt, %a, %z : i32
        scf.if %lt0 {
          memref.store %z, %arg1[%i, %j] : memref<4x4xi32>
        } else {
          %gt10 = arith.cmpi sgt, %a, %ten : i32
          scf.if %gt10 {
            memref.store %ten, %arg1[%i, %j] : memref<4x4xi32>
          } else {
            memref.store %a, %arg1[%i, %j] : memref<4x4xi32>
          }
        }
      }
    }
    return
  }
}
