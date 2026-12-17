include(CMakePackageConfigHelpers)

# Both exports provide timestral::timestral. The consumer selects one, just as
# it would when building Timestral as a subdirectory.
set(config_dir "${CMAKE_INSTALL_LIBDIR}/cmake/timestral")
foreach(linkage static shared)
  install(TARGETS timestral_${linkage} EXPORT timestral-${linkage}
    ARCHIVE DESTINATION "${CMAKE_INSTALL_LIBDIR}" LIBRARY DESTINATION "${CMAKE_INSTALL_LIBDIR}")
  install(EXPORT timestral-${linkage} NAMESPACE timestral:: DESTINATION "${config_dir}")
endforeach()
install(FILES include/timestral.h DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}")
install(FILES "$<TARGET_FILE:nn::nn>" DESTINATION "${CMAKE_INSTALL_LIBDIR}/timestral")
configure_package_config_file(cmake/timestralConfig.cmake.in timestralConfig.cmake
  INSTALL_DESTINATION "${config_dir}" PATH_VARS CMAKE_INSTALL_LIBDIR)
write_basic_package_version_file(timestralConfigVersion.cmake COMPATIBILITY SameMajorVersion)
install(FILES "${CMAKE_CURRENT_BINARY_DIR}/timestralConfig.cmake"
              "${CMAKE_CURRENT_BINARY_DIR}/timestralConfigVersion.cmake" DESTINATION "${config_dir}")

# pkg-config --static adds private dependencies but does not force the linker
# to prefer an archive. Also provide an explicit, deterministic static link.
file(RELATIVE_PATH pc_prefix "${CMAKE_INSTALL_FULL_LIBDIR}/pkgconfig" "${CMAKE_INSTALL_PREFIX}")
string(REGEX REPLACE "/$" "" pc_prefix "${pc_prefix}")
file(RELATIVE_PATH pc_include "${CMAKE_INSTALL_PREFIX}" "${CMAKE_INSTALL_FULL_INCLUDEDIR}")
set(pc_blas "")
if(TIMESTRAL_USE_BLAS)
  if(APPLE)
    set(pc_blas "-framework Accelerate")
  else()
    set(pc_blas "-lopenblas")
  endif()
endif()
set(pc_libs "-L\${libdir} -ltimestral")
set(pc_private "\${libdir}/timestral/libnn.a ${pc_blas} -pthread -lm")
configure_file(cmake/timestral.pc.in timestral.pc @ONLY)
set(pc_libs "\${libdir}/libtimestral.a ${pc_private}")
set(pc_private "")
configure_file(cmake/timestral.pc.in timestral-static.pc @ONLY)
install(FILES "${CMAKE_CURRENT_BINARY_DIR}/timestral.pc"
              "${CMAKE_CURRENT_BINARY_DIR}/timestral-static.pc" DESTINATION "${CMAKE_INSTALL_LIBDIR}/pkgconfig")

set(license_dir "${CMAKE_INSTALL_DATADIR}/licenses/timestral")
install(FILES LICENSE NOTICE licenses/Timestral-Apache-2.0.txt DESTINATION "${license_dir}")
install(FILES "${timestral_nn_license}" DESTINATION "${license_dir}" RENAME libnn-LICENSE)
install(FILES "${yyjson_SOURCE_DIR}/LICENSE" DESTINATION "${license_dir}" RENAME yyjson-LICENSE)
install(FILES man/libtimestral.3 DESTINATION "${CMAKE_INSTALL_MANDIR}/man3")
if(TIMESTRAL_BUILD_CLI)
  install(TARGETS timestral_cli RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}")
  install(FILES man/timestral.1 DESTINATION "${CMAKE_INSTALL_MANDIR}/man1")
endif()
