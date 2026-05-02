{
  perSystem =
    {
      pkgs,
      config,
      ...
    }:
    let
      pure = true;

      # formatters = builtins.attrValues config.treefmt.build.programs;
      # hooks = config.pre-commit.settings.enabledPackages;
      packages = with pkgs; [
        act # Run your GitHub Actions locally
        git # Distributed version control system
        uv # python manager
      ];

      buildInputs = packages; # ++ formatters ++ hooks;

      shellHook = ''
        # ${config.pre-commit.shellHook or ""}
      '';
    in
    {
      devShells.default = pkgs.mkShell {
        inherit buildInputs;
        inherit shellHook;
        inherit pure;
      };
    };
}
