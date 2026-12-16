{
  lib,
  newScope,
  releaseVersion ? null,
  revision,
  rocmPackages,
}:

lib.makeScope newScope (self: {
  ffmpeg-lgpl = self.callPackage ./ffmpeg-lgpl.nix { };
  gufo = self.callPackage ./package.nix { inherit releaseVersion revision rocmPackages; };
  mkServe = self.callPackage ./mk-serve.nix { };
})
