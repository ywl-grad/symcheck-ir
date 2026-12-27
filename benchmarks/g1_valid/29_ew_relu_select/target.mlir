module {
  func.func @relu(%arg0: memref<4x4xi32>, %arg1: memref<4x4xi32>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    %z = arith.constant 0 : i32
    scf.for %i = %c0 to %c4 step %c1 {
      scf.for %j = %c0 to %c4 step %c1 {
        %a = memref.load %arg0[%i, %j] : memref<4x4xi32>
        %cond = arith.cmpi sgt, %a, %z : i32
        %v = arith.select %cond, %a, %z : i32
        memref.store %v, %arg1[%i, %j] : memref<4x4xi32>
      }
    }
    return
  }
}
