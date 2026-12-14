#pragma OPENCL EXTENSION cl_qcom_dot_product8 : enable
__kernel void probe(__global int* o){
  uint a = 0xFF02FD04u;  // bytes (lsb first): 4, -3(0xFD), 2, -1(0xFF)  / unsigned: 4,253,2,255
  uint b = 0x01020304u;  // 4,3,2,1
  o[0] = qcom_dot8_acc(a,b,100);
  o[1] = (int)qcom_udot8_acc(a,b,100u);
  o[2] = qcom_dot8_acc(b,a,0);
}
