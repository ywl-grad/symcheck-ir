module {
  func.func @fp_relu(%arg0: memref<2x2xf32>, %arg1: memref<2x2xf32>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %z = arith.constant 0.0 : f32
    scf.for %i = %c0 to %c2 step %c1 {
      scf.for %j = %c0 to %c2 step %c1 {
        %a = memref.load %arg0[%i, %j] : memref<2x2xf32>
        %cond = arith.cmpf ogt, %a, %z : f32
        %v = arith.select %cond, %a, %z : f32
        memref.store %v, %arg1[%i, %j] : memref<2x2xf32>
      }
    }
    return
  }
}
