{ pkgs? import <nixpkgs> {} }:

pkgs.mkShell {
  buildInputs = with pkgs; [
    python312  # ou votre version
    stdenv.cc.cc.lib
    libGL
    glib
    libxcb
    zlib
  ];

  shellHook = ''
    export LD_LIBRARY_PATH=${pkgs.lib.makeLibraryPath [
      pkgs.stdenv.cc.cc.lib
      pkgs.libGL
      pkgs.glib
      pkgs.xorg.libxcb
      pkgs.zlib
    ]}
  '';
}
