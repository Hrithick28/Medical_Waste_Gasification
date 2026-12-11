%% ================================================================
%  MEDICAL WASTE GASIFICATION
%  1-D FLUIDIZED-BED HYDRODYNAMIC MODEL
%
%  Purpose:
%  Estimate Umf, pressure drop, Reynolds number, axial pressure
%  profile and the effect of an agglomeration correction factor.
%
%  Project:
%  1D Hydrodynamic-Kinetic Modeling and TEA of
%  Decentralized Medical Waste Gasification
%
%  IMPORTANT:
%  Feed/particle properties must come from the project's validated
%  dataset or literature source. No feed properties are fabricated here.
%
%  Main model:
%       Ergun equation
%       Wen-Yu minimum fluidization correlation
%       1-D axial pressure-drop model
%       Agglomeration correction:
%             d_p,eff = psi_agg * d_p
%
%  psi_agg = 1 corresponds to the baseline non-agglomerated case.
%
% ================================================================

clear;
clc;
close all;
set(0, 'DefaultFigureVisible', 'off');

% Set output directory to Results subfolder
scriptPath = fileparts(mfilename('fullpath'));
outputDir = fullfile(scriptPath, 'Results');
if ~exist(outputDir, 'dir')
    mkdir(outputDir);
end

fprintf('\n');
fprintf('===============================================================\n');
fprintf(' MEDICAL WASTE GASIFICATION - 1-D HYDRODYNAMIC MODEL\n');
fprintf('===============================================================\n\n');


%% ================================================================
% 1. USER / DATASET INPUTS
% ================================================================

fprintf('--- INPUT PARAMETERS ---\n');

% ------------------------------------------------
% PARTICLE / FEED PROPERTIES
% ------------------------------------------------
%
% IMPORTANT:
% Replace these values ONLY with values supported by your
% Representative_Properties dataset/literature.
%
% The script asks for them so that no unsupported values
% are silently introduced.

rho_p = 900;        % kg/m3 - GENERIC REFERENCE: typical bulk density of polyolefin plastic (polypropylene/polyethylene range). NOT measured in any of the 5 project papers. Feed A (MW-S1, C=81.81%, H=12.17%) is consistent with this material class but density itself is not reported.
dp = 0.00075;       % m - LITERATURE: midpoint of 0.5-1.0 mm particle size range reported for medical waste feed in Qin et al. 2023 (P04), page 2, Section 2.1.

% Optional particle sphericity
phi = 1.0;          % - ASSUMED: sphericity not reported anywhere in project literature; using the script's own documented fallback (spherical assumption).

% Bed voidage at minimum fluidization
% If experimentally/literature determined, enter that value.
% Otherwise the model estimates it using the Wen-Yu relationship.
eps_mf_input = 0.40; % - ASSUMED: not reported anywhere in project literature; using the script's own documented default.
                      '(enter NaN to estimate): ']);


% ------------------------------------------------
% FLUIDIZING GAS PROPERTIES
% ------------------------------------------------

fprintf('\nFluidizing gas properties:\n');

rho_g = 0.2774;     % kg/m3 - COMPUTED: air density at 1000°C, 1 atm via ideal gas law (PM/RT), NOT a literature or measured value.
mu_g = 4.79e-5;     % Pa.s - COMPUTED: air dynamic viscosity at 1000°C via Sutherland's law, NOT a literature or measured value.


% ------------------------------------------------
% OPERATING CONDITIONS
% ------------------------------------------------

fprintf('\nOperating conditions:\n');

T = 1273.15;        % K (1000°C) - matches DWSIM plasma base case T=1000°C (VAL-01 conditions) for consistency across workstreams.
P = 101325;         % Pa (1 atm)

g = 9.81;                         % gravitational acceleration [m/s^2]


% ------------------------------------------------
% BED / REACTOR GEOMETRY
% ------------------------------------------------

fprintf('\nReactor geometry:\n');

H0 = 0.3;           % m - ASSUMED: generic pilot/bench-scale bed height. NOT sourced from any of the 5 papers (none describe an actual fluidized-bed apparatus - confirmed separately). This is a placeholder design value only.
D = 0.05;           % m - ASSUMED: generic pilot/bench-scale bed diameter. Same caveat as H0 above.

A = pi * D^2 / 4;                % cross-sectional area [m^2]


% ------------------------------------------------
% AGGLOMERATION PARAMETER
% ------------------------------------------------

fprintf('\nAgglomeration model:\n');

psi_agg = 1.0;      % baseline, no agglomeration correction
                 '(baseline = 1.0): ']);


%% ================================================================
% 2. BASIC INPUT VALIDATION
% ================================================================

if rho_p <= 0
    error('rho_p must be greater than zero.');
end

if dp <= 0
    error('Particle diameter must be greater than zero.');
end

if rho_g <= 0
    error('Gas density must be greater than zero.');
end

if mu_g <= 0
    error('Gas viscosity must be greater than zero.');
end

if phi <= 0 || phi > 1
    error('Particle sphericity must be between 0 and 1.');
end

if H0 <= 0 || D <= 0
    error('Bed dimensions must be greater than zero.');
end

if psi_agg <= 0
    error('psi_agg must be greater than zero.');
end


%% ================================================================
% 3. EFFECTIVE PARTICLE SIZE
% ================================================================

% Agglomeration correction
dp_eff = psi_agg * dp;

fprintf('\nEffective particle diameter:\n');
fprintf('Original d_p       = %.6e m\n', dp);
fprintf('psi_agg             = %.4f\n', psi_agg);
fprintf('Effective d_p       = %.6e m\n', dp_eff);


%% ================================================================
% 4. PARTICLE-TO-GAS DENSITY RATIO
% ================================================================

density_ratio = rho_p / rho_g;

fprintf('\nDensity ratio rho_p/rho_g = %.4f\n', density_ratio);


%% ================================================================
% 5. ARCHIMEDES NUMBER
% ================================================================

Ar = (g * dp_eff^3 * rho_g * (rho_p - rho_g)) / (mu_g^2);

fprintf('\nArchimedes number:\n');
fprintf('Ar = %.6e\n', Ar);


%% ================================================================
% 6. MINIMUM FLUIDIZATION VELOCITY
%    WEN-YU CORRELATION
% ================================================================

% Wen-Yu:
%
% Re_mf = sqrt(33.7^2 + 0.0408*Ar) - 33.7

Re_mf = sqrt(33.7^2 + 0.0408 * Ar) - 33.7;


% Calculate Umf
%
% Re_mf = rho_g * Umf * dp_eff / mu_g

Umf = Re_mf * mu_g / (rho_g * dp_eff);


fprintf('\n---------------------------------------------------------------\n');
fprintf('MINIMUM FLUIDIZATION RESULTS\n');
fprintf('---------------------------------------------------------------\n');

fprintf('Re_mf = %.6f\n', Re_mf);
fprintf('Umf   = %.6e m/s\n', Umf);


%% ================================================================
% 7. ESTIMATE VOIDAGE AT MINIMUM FLUIDIZATION
% ================================================================

if isnan(eps_mf_input)

    % A simple empirical estimate is used only when no validated
    % experimental/literature value is supplied.
    %
    % This estimate should be replaced by a source-supported
    % value for final publication.

    eps_mf = 0.40;

    fprintf('\nNo eps_mf supplied.\n');
    fprintf('Temporary baseline eps_mf = %.3f\n', eps_mf);
    fprintf('For final research use, replace with a validated value.\n');

else

    eps_mf = eps_mf_input;

end


if eps_mf <= 0 || eps_mf >= 1
    error('eps_mf must be between 0 and 1.');
end


%% ================================================================
% 8. ERGUN PRESSURE DROP AT MINIMUM FLUIDIZATION
% ================================================================

% Ergun equation:
%
% DeltaP/H =
%
% 150 * mu * (1-eps)^2 * U
% --------------------------------
%        phi^2 * dp^2 * eps^3
%
% +
%
% 1.75 * rho_g * (1-eps) * U^2
% --------------------------------
%        phi * dp * eps^3

dPvisc_mf = ...
    150 * mu_g * (1-eps_mf)^2 * Umf / ...
    (phi^2 * dp_eff^2 * eps_mf^3);

dPinert_mf = ...
    1.75 * rho_g * (1-eps_mf) * Umf^2 / ...
    (phi * dp_eff * eps_mf^3);

dP_mf_per_m = dPvisc_mf + dPinert_mf;

dP_mf = dP_mf_per_m * H0;


fprintf('\nPressure drop at minimum fluidization:\n');
fprintf('Viscous contribution = %.6f Pa/m\n', dPvisc_mf);
fprintf('Inertial contribution = %.6f Pa/m\n', dPinert_mf);
fprintf('Total dP/H            = %.6f Pa/m\n', dP_mf_per_m);
fprintf('Bed pressure drop     = %.6f Pa\n', dP_mf);


%% ================================================================
% 9. GAS VELOCITY RANGE
% ================================================================

% Study from 0.2 Umf to 5 Umf

Umin = 0.2 * Umf;
Umax = 5.0 * Umf;

N = 300;

U = linspace(Umin, Umax, N);


%% ================================================================
% 10. REYNOLDS NUMBER
% ================================================================

Re = rho_g .* U .* dp_eff ./ mu_g;


%% ================================================================
% 11. ERGUN PRESSURE DROP CURVE
% ================================================================

dP_visc = ...
    150 * mu_g .* (1-eps_mf).^2 .* U ./ ...
    (phi^2 * dp_eff^2 * eps_mf^3);

dP_inert = ...
    1.75 * rho_g .* (1-eps_mf) .* U.^2 ./ ...
    (phi * dp_eff * eps_mf^3);

dP_per_m = dP_visc + dP_inert;

dP_bed = dP_per_m * H0;


%% ================================================================
% 12. FLOW RATE
% ================================================================

Q = U * A;


%% ================================================================
% 13. FLUIDIZATION REGIME
% ================================================================

regime = strings(size(U));

for i = 1:length(U)

    if U(i) < Umf
        regime(i) = "Fixed/packed bed";
    elseif U(i) < 1.5 * Umf
        regime(i) = "Minimum fluidization region";
    elseif U(i) < 3 * Umf
        regime(i) = "Fluidized region";
    else
        regime(i) = "High-velocity fluidization";
    end

end


%% ================================================================
% 14. AXIAL BED PROFILE
% ================================================================

Nz = 100;

z = linspace(0, H0, Nz)';


%% ================================================================
% 15. AXIAL VELOCITY PROFILE
% ================================================================

% In a 1-D constant-area model with incompressible/constant-density
% gas approximation, superficial velocity is approximately constant.
%
% Therefore:
%
% U(z) = U0

U_operating = 2 * Umf;

U_z = U_operating * ones(size(z));


%% ================================================================
% 16. AXIAL PRESSURE PROFILE
% ================================================================

Re_operating = rho_g * U_operating * dp_eff / mu_g;


dPdz_operating = ...
    150 * mu_g * (1-eps_mf)^2 * U_operating / ...
    (phi^2 * dp_eff^2 * eps_mf^3) ...
    + ...
    1.75 * rho_g * (1-eps_mf) * U_operating^2 / ...
    (phi * dp_eff * eps_mf^3);


P_z = P - dPdz_operating .* z;


%% ================================================================
% 17. WALL SHEAR STRESS
% ================================================================

% A simple characteristic estimate for wall shear stress
% based on the gas viscosity and velocity gradient scale.

tau_wall = mu_g * U_operating / H0;


%% ================================================================
% 18. OPERATING POINT
% ================================================================

Q_operating = U_operating * A;

dP_operating = dPdz_operating * H0;


%% ================================================================
% 19. EFFECT OF AGGLOMERATION
% ================================================================

psi_values = linspace(0.8, 2.0, 100);

Umf_psi = zeros(size(psi_values));
Re_mf_psi = zeros(size(psi_values));
dP_psi = zeros(size(psi_values));

for i = 1:length(psi_values)

    dp_i = psi_values(i) * dp;

    Ar_i = ...
        (g * dp_i^3 * rho_g * (rho_p-rho_g)) / ...
        mu_g^2;

    Re_i = sqrt(33.7^2 + 0.0408 * Ar_i) - 33.7;

    Umf_i = Re_i * mu_g / (rho_g * dp_i);

    Umf_psi(i) = Umf_i;
    Re_mf_psi(i) = Re_i;

    dPvisc_i = ...
        150 * mu_g * (1-eps_mf)^2 * Umf_i / ...
        (phi^2 * dp_i^2 * eps_mf^3);

    dPinert_i = ...
        1.75 * rho_g * (1-eps_mf) * Umf_i^2 / ...
        (phi * dp_i * eps_mf^3);

    dP_psi(i) = (dPvisc_i + dPinert_i) * H0;

end


%% ================================================================
% 20. DISPLAY MAIN RESULTS
% ================================================================

fprintf('\n');
fprintf('===============================================================\n');
fprintf(' FINAL HYDRODYNAMIC RESULTS\n');
fprintf('===============================================================\n');

fprintf('Particle diameter       : %.6e m\n', dp);
fprintf('Effective diameter      : %.6e m\n', dp_eff);
fprintf('Particle density        : %.4f kg/m^3\n', rho_p);
fprintf('Gas density             : %.6f kg/m^3\n', rho_g);
fprintf('Gas viscosity           : %.6e Pa.s\n', mu_g);
fprintf('Temperature             : %.2f K\n', T);
fprintf('Pressure                : %.2f Pa\n', P);
fprintf('Bed height              : %.4f m\n', H0);
fprintf('Bed diameter            : %.4f m\n', D);
fprintf('Agglomeration factor    : %.4f\n', psi_agg);
fprintf('Archimedes number       : %.6e\n', Ar);
fprintf('Reynolds at Umf         : %.6f\n', Re_mf);
fprintf('Minimum fluidization U  : %.6e m/s\n', Umf);
fprintf('Operating velocity      : %.6e m/s\n', U_operating);
fprintf('Operating Reynolds No.  : %.6f\n', Re_operating);
fprintf('Operating flow rate     : %.6e m^3/s\n', Q_operating);
fprintf('Operating pressure drop : %.6f Pa\n', dP_operating);
fprintf('Wall shear estimate     : %.6e Pa\n', tau_wall);

fprintf('===============================================================\n');


%% ================================================================
% 21. PLOT 1 — PRESSURE DROP VS SUPERFICIAL VELOCITY
% ================================================================

figure;

plot(U, dP_bed, 'LineWidth', 2);
hold on;

xline(Umf, '--', 'U_{mf}', 'LineWidth', 1.5);

xlabel('Superficial gas velocity, U [m/s]');
ylabel('Bed pressure drop, \DeltaP [Pa]');
title('Pressure Drop vs Superficial Gas Velocity');

grid on;


%% ================================================================
% 22. PLOT 2 — REYNOLDS NUMBER VS VELOCITY
% ================================================================

figure;

plot(U, Re, 'LineWidth', 2);
hold on;

xline(Umf, '--', 'U_{mf}', 'LineWidth', 1.5);

xlabel('Superficial gas velocity, U [m/s]');
ylabel('Particle Reynolds number, Re_p [-]');
title('Particle Reynolds Number vs Gas Velocity');

grid on;


%% ================================================================
% 23. PLOT 3 — AXIAL PRESSURE PROFILE
% ================================================================

figure;

plot(z, P_z, 'LineWidth', 2);

xlabel('Axial position, z [m]');
ylabel('Pressure [Pa]');
title('1-D Axial Pressure Profile');

grid on;


%% ================================================================
% 24. PLOT 4 — AXIAL VELOCITY PROFILE
% ================================================================

figure;

plot(z, U_z, 'LineWidth', 2);

xlabel('Axial position, z [m]');
ylabel('Superficial velocity [m/s]');
title('1-D Axial Gas Velocity Profile');

grid on;


%% ================================================================
% 25. PLOT 5 — AGGLOMERATION EFFECT ON Umf
% ================================================================

figure;

plot(psi_values, Umf_psi, 'LineWidth', 2);
hold on;

xline(psi_agg, '--', '\psi_{agg}', 'LineWidth', 1.5);

xlabel('Agglomeration correction factor, \psi_{agg} [-]');
ylabel('Minimum fluidization velocity, U_{mf} [m/s]');
title('Effect of Agglomeration on Minimum Fluidization Velocity');

grid on;


%% ================================================================
% 26. PLOT 6 — AGGLOMERATION EFFECT ON PRESSURE DROP
% ================================================================

figure;

plot(psi_values, dP_psi, 'LineWidth', 2);
hold on;

xline(psi_agg, '--', '\psi_{agg}', 'LineWidth', 1.5);

xlabel('Agglomeration correction factor, \psi_{agg} [-]');
ylabel('Bed pressure drop at Umf [Pa]');
title('Effect of Agglomeration on Bed Pressure Drop');

grid on;


%% ================================================================
% 27. PLOT 7 — FLOW RATE VS PRESSURE DROP
% ================================================================

figure;

plot(Q, dP_bed, 'LineWidth', 2);

xlabel('Volumetric flow rate, Q [m^3/s]');
ylabel('Bed pressure drop, \DeltaP [Pa]');
title('Flow Rate vs Bed Pressure Drop');

grid on;


%% ================================================================
% 28. RESULTS TABLE
% ================================================================

Results = table( ...
    dp, ...
    dp_eff, ...
    rho_p, ...
    rho_g, ...
    mu_g, ...
    T, ...
    P, ...
    H0, ...
    D, ...
    phi, ...
    psi_agg, ...
    Ar, ...
    Re_mf, ...
    Umf, ...
    U_operating, ...
    Re_operating, ...
    Q_operating, ...
    dP_operating, ...
    tau_wall, ...
    'VariableNames', { ...
    'ParticleDiameter_m', ...
    'EffectiveDiameter_m', ...
    'ParticleDensity_kg_m3', ...
    'GasDensity_kg_m3', ...
    'GasViscosity_Pa_s', ...
    'Temperature_K', ...
    'Pressure_Pa', ...
    'BedHeight_m', ...
    'BedDiameter_m', ...
    'Sphericity', ...
    'PsiAgg', ...
    'ArchimedesNumber', ...
    'Re_mf', ...
    'Umf_m_s', ...
    'OperatingVelocity_m_s', ...
    'OperatingReynolds', ...
    'OperatingFlowRate_m3_s', ...
    'OperatingPressureDrop_Pa', ...
    'WallShearStress_Pa'});


%% ================================================================
% 29. VELOCITY CURVE TABLE
% ================================================================

VelocityResults = table( ...
    U(:), ...
    Re(:), ...
    dP_visc(:), ...
    dP_inert(:), ...
    dP_per_m(:), ...
    dP_bed(:), ...
    Q(:), ...
    regime(:), ...
    'VariableNames', { ...
    'Velocity_m_s', ...
    'ParticleReynolds', ...
    'ViscousPressureGradient_Pa_m', ...
    'InertialPressureGradient_Pa_m', ...
    'TotalPressureGradient_Pa_m', ...
    'BedPressureDrop_Pa', ...
    'FlowRate_m3_s', ...
    'FluidizationRegime'});


%% ================================================================
% 30. AGGLOMERATION STUDY TABLE
% ================================================================

AgglomerationResults = table( ...
    psi_values(:), ...
    Umf_psi(:), ...
    Re_mf_psi(:), ...
    dP_psi(:), ...
    'VariableNames', { ...
    'PsiAgg', ...
    'Umf_m_s', ...
    'Re_mf', ...
    'BedPressureDropAtUmf_Pa'});


%% ================================================================
% 31. EXPORT RESULTS
% ================================================================

fprintf('\nSaving results...\n');

writetable(Results, ...
    fullfile(outputDir, 'Hydrodynamic_Main_Results.xlsx'));

writetable(VelocityResults, ...
    fullfile(outputDir, 'Hydrodynamic_Velocity_Study.xlsx'));

writetable(AgglomerationResults, ...
    fullfile(outputDir, 'Hydrodynamic_Agglomeration_Study.xlsx'));


%% ================================================================
% 32. SAVE MATLAB WORKSPACE
% ================================================================

save(fullfile(outputDir, 'Medical_Waste_Hydrodynamics_Workspace.mat'));


%% ================================================================
% 33. FINAL MESSAGE
% ================================================================

fprintf('\n');
fprintf('===============================================================\n');
fprintf(' HYDRODYNAMIC SIMULATION COMPLETED\n');
fprintf('===============================================================\n');

fprintf('\nFiles generated:\n');
fprintf('1. Hydrodynamic_Main_Results.xlsx\n');
fprintf('2. Hydrodynamic_Velocity_Study.xlsx\n');
fprintf('3. Hydrodynamic_Agglomeration_Study.xlsx\n');
fprintf('4. Medical_Waste_Hydrodynamics_Workspace.mat\n');

fprintf('\nFigures generated:\n');
fprintf('- Pressure drop vs velocity\n');
fprintf('- Reynolds number vs velocity\n');
fprintf('- Axial pressure profile\n');
fprintf('- Axial velocity profile\n');
fprintf('- Agglomeration effect on Umf\n');
fprintf('- Agglomeration effect on pressure drop\n');
fprintf('- Flow rate vs pressure drop\n');

fprintf('\nModel completed successfully.\n');
fprintf('===============================================================\n');