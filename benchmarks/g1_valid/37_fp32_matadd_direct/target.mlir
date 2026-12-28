module {
  func.func @fp_add(%arg0: memref<2x2xf32>, %arg1: memref<2x2xf32>, %arg2: memref<2x2xf32>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    scf.for %i = %c0 to %c2 step %c1 {
      scf.for %j = %c0 to %c2 step %c1 {
        %a = memref.load %arg0[%i, %j] : memref<2x2xf32>
        %b = memref.load %arg1[%i, %j] : memref<2x2xf32>
        %v = arith.addf %a, %b : f32
        memref.store %v, %arg2[%i, %j] : memref<2x2xf32>
      }
    }
    return
  }
}
