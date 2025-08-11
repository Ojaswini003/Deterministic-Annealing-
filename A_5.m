% A_5.m
clear all; close all;

% Load dataset
data = load('/MATLAB Drive/Dataset2.mat');
X = data.X; % 100x2 matrix
N = size(X, 1); % Should be 100
k = 4; % Number of clusters

% Parameters
beta = 0.001; alpha = 1.1; beta_max = 5;
G = zeros(k, N); P = 1/k * ones(k, N);
Y_base = repmat(mean(X), [k, 1]); % Initial centroids

while beta <= beta_max
    D_old = inf;
    while 1
        for j = 1:k
            tmp = repmat(Y_base(j,:), [N 1]) - X;
            tmp2 = tmp .* tmp;
            G(j,:) = sum(tmp2, 2);
        end
        G1 = G - repmat(max(G,[],1), [k, 1]);
        P_num = exp(-beta * G1);
        P_den = sum(P_num, 1);
        P = P_num ./ repmat(P_den, [k, 1]);
        Py = sum(P, 2);
        Y_base = (P * X) ./ repmat(Py, [1 2]) + 0.001 * rand(k, 2);
        D = sum(sum(P .* G));
        
        if (abs(D_old - D) / D < 0.00001)
            break;
        else
            D_old = D;
        end
    end
    beta = alpha * beta;
end

% Compute objective (transpose P to NxK)
P_base = P'; % NxK for consistency
obj_base = compute_objective(reshape(Y_base, [], 1), X, P_base, beta, N, k, 2);

% Save results
save('A5_results.mat', 'Y_base', 'P_base', 'obj_base', 'X');

% Plot
figure(1); scatter(X(:,1), X(:,2), 10, 'b.'); hold on;
scatter(Y_base(:,1), Y_base(:,2), 100, 'g^', 'LineWidth', 2);
title('Baseline DA Clustering'); xlabel('X1'); ylabel('X2');
saveas(gcf, 'A5_plot.png'); hold off;

% Objective function
function J = compute_objective(Y_flat, X, P, beta, N, k, D)
    Y = reshape(Y_flat, k, D);
    J_dist = 0; J_entropy = 0;
    for i = 1:N
        for j = 1:k
            dist = norm(X(i,:) - Y(j,:))^2;
            J_dist = J_dist + (1/N) * P(i,j) * dist;
            J_entropy = J_entropy + (1/N) * P(i,j) * log(P(i,j) + eps);
        end
    end
    J = J_dist + (1/beta) * J_entropy;
end