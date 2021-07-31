Merge "sphereExtTriMesh.stl";
//+
SetFactory("OpenCASCADE");
Circle(1) = {0, 0, 0, 1, 0, 2*Pi};
//+
Recursive Delete {
  Surface{1}; 
}
