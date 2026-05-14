PREFIX=/usr/local
sudo rm -f  $PREFIX/lib/libtbb.so* $PREFIX/lib/libtbbmalloc.so* $PREFIX/lib/libtbbbind*.so* 2>/dev/null || true
sudo rm -f  $PREFIX/lib64/libtbb.so* $PREFIX/lib64/libtbbmalloc.so* $PREFIX/lib64/libtbbbind*.so* 2>/dev/null || true
sudo rm -rf $PREFIX/include/oneapi/ 2>/dev/null || true
sudo rm -rf $PREFIX/include/tbb/ 2>/dev/null || true
sudo rm -rf $PREFIX/lib/cmake/TBB $PREFIX/lib64/cmake/TBB 2>/dev/null || true
sudo rm -f  $PREFIX/lib/pkgconfig/tbb.pc $PREFIX/lib64/pkgconfig/tbb.pc 2>/dev/null || true
sudo ldconfig